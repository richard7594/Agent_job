import os
import sys
import time

from dotenv import load_dotenv

from crewai import Agent, Crew, Process, Task, LLM
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool, SerperDevTool
from pydantic import BaseModel, Field
from typing import Optional, Type
import datetime
import requests

# --- Correctif de compatibilité Groq / litellm -----------------------------
# CrewAI 1.14.7 ajoute un flag "cache_breakpoint" aux messages (optimisation de
# cache de prompt). Certains fournisseurs comme Groq rejettent ce champ inconnu
# ("property 'cache_breakpoint' is unsupported"). On neutralise ce flag : c'est
# sans impact sur les résultats, ça désactive juste une optimisation de cache.
def _desactiver_cache_breakpoint():
    import crewai.llms.cache as _cache

    def _noop(message):
        return message

    _cache.mark_cache_breakpoint = _noop
    # Les exécuteurs importent la fonction par son nom : on patche aussi leurs
    # références déjà chargées.
    for mod_name in (
        "crewai.agents.crew_agent_executor",
        "crewai.experimental.agent_executor",
    ):
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "mark_cache_breakpoint"):
                mod.mark_cache_breakpoint = _noop
        except Exception:
            pass


_desactiver_cache_breakpoint()
# ---------------------------------------------------------------------------

# On charge les variables d'environnement depuis le fichier .env
# (notamment SERPER_API_KEY et GEMINI_API_KEY).
load_dotenv()

# 1. On configure le modèle.
# Le modèle est choisi selon les clés disponibles dans .env, dans cet ordre :
#   1) Bedrock (AWS, premier choix)                    -> identifiants AWS
#   2) Groq    (free tier + tool calling)              -> GROQ_API_KEY
#   3) Gemini  (free tier bridé, sinon payant)         -> GEMINI_API_KEY
#   4) Ollama  (local, repli si aucune clé en ligne)
# Tu peux forcer n'importe quel modèle via la variable MODEL_NAME dans .env
# (ex : MODEL_NAME=bedrock/anthropic.claude-3-5-haiku-20241022-v1:0).
modele_force = os.getenv("MODEL_NAME")

# On considère Bedrock comme configuré si des identifiants AWS sont présents.
bedrock_pret = bool(
    os.getenv("AWS_ACCESS_KEY_ID")
    or os.getenv("AWS_PROFILE")
    or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
)
# Modèle Bedrock par défaut (économique et compatible tool calling).
# Surchargeable via BEDROCK_MODEL dans .env. Si l'ID est refusé, essaie la
# version préfixée par région, ex : bedrock/us.amazon.nova-lite-v1:0
bedrock_model = os.getenv("BEDROCK_MODEL", "bedrock/amazon.nova-lite-v1:0")

if modele_force:
    mon_llm = LLM(model=modele_force)
elif bedrock_pret:
    print(f"Utilisation de Bedrock : {bedrock_model}")
    mon_llm = LLM(model=bedrock_model)
elif os.getenv("GROQ_API_KEY"):
    mon_llm = LLM(model="groq/llama-3.3-70b-versatile")
elif os.getenv("GEMINI_API_KEY"):
    mon_llm = LLM(model="gemini/gemini-2.5-flash")
else:
    print("Aucune clé en ligne trouvée -> repli sur Ollama (llama3.1).")
    mon_llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434")

# 2. Les outils.
# - SerperDevTool : recherche web via l'API Google Serper (gère les opérateurs site:, etc.)
# - ScrapeWebsiteTool : extrait le contenu texte d'une page web


def _est_locale(segment: str) -> bool:
    """Détecte un segment de langue d'URL type 'en-US', 'fr-FR', 'en_GB'."""
    return len(segment) == 5 and segment[2] in "-_"


class OffresCarriereInput(BaseModel):
    ats_url: str = Field(
        ...,
        description=(
            "URL ou slug du board ATS de l'entreprise, ex : "
            "https://jobs.lever.co/ippon ou https://boards.greenhouse.io/zscaler"
        ),
    )
    mots_cles: Optional[str] = Field(
        default="",
        description="Filtre optionnel sur l'intitulé (ex : 'DevOps'). Vide = toutes les offres.",
    )


class OffresCarriereTool(BaseTool):
    """Récupère les offres directement depuis le site carrière/ATS d'une entreprise
    (Greenhouse ou Lever) via leur API JSON publique : données structurées et fiables."""

    name: str = "offres_site_carriere"
    description: str = (
        "Récupère les offres d'emploi DIRECTEMENT depuis le site carrière/ATS d'une "
        "entreprise en JSON structuré (intitulé, localisation, date, lien). Gère les ATS "
        "Greenhouse, Lever, SmartRecruiters et Workday. Fournis l'URL du board ATS de "
        "l'entreprise. Filtre optionnel par mots-clés sur l'intitulé. "
        "Si l'URL n'est pas un de ces ATS, l'outil le signale : utilise alors la recherche web."
    )
    args_schema: Type[BaseModel] = OffresCarriereInput

    def _run(self, ats_url: str, mots_cles: str = "") -> str:
        url = (ats_url or "").strip().rstrip("/")
        mots = (mots_cles or "").strip().lower()
        try:
            if "greenhouse.io" in url:
                slug = url.split("greenhouse.io/")[-1].split("/")[0].split("?")[0]
                offres = self._greenhouse(slug)
            elif "lever.co" in url:
                slug = url.split("lever.co/")[-1].split("/")[0].split("?")[0]
                offres = self._lever(slug)
            elif "smartrecruiters.com" in url:
                offres = self._smartrecruiters(url)
            elif "myworkdayjobs.com" in url:
                offres = self._workday(url)
            else:
                return (
                    "URL sans API publique connue (ni Greenhouse, Lever, SmartRecruiters, "
                    "Workday). NE NÉGLIGE PAS cette entreprise : utilise plutôt la recherche "
                    "web (SerperDevTool) ciblée sur son site carrière, ex. "
                    "'<entreprise> DevOps France site:<son_domaine>'."
                )
        except Exception as e:
            return (
                f"Erreur en récupérant les offres de {url} : {e}. "
                "Tu peux tenter une recherche web ciblée sur cette entreprise à la place."
            )

        if mots:
            offres = [o for o in offres if mots in o["titre"].lower()]
        if not offres:
            suffixe = f" avec '{mots_cles}'." if mots else "."
            return f"Aucune offre trouvée sur {url}{suffixe}"

        lignes = [
            f"- {o['titre']} | {o['lieu']} | {o['date']} | {o['lien']}"
            for o in offres[:40]
        ]
        return f"{len(offres)} offre(s) sur {url} :\n" + "\n".join(lignes)

    def _greenhouse(self, slug: str):
        r = requests.get(
            f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs", timeout=20
        )
        r.raise_for_status()
        out = []
        for j in r.json().get("jobs", []):
            date = (j.get("updated_at") or j.get("first_published") or "")[:10]
            out.append({
                "titre": j.get("title", "?"),
                "lieu": (j.get("location") or {}).get("name", "Non spécifié"),
                "date": date or "Non spécifié",
                "lien": j.get("absolute_url", ""),
            })
        return out

    def _lever(self, slug: str):
        r = requests.get(
            f"https://api.lever.co/v0/postings/{slug}?mode=json", timeout=20
        )
        r.raise_for_status()
        out = []
        for j in r.json():
            cat = j.get("categories") or {}
            created = j.get("createdAt")
            date = "Non spécifié"
            if isinstance(created, (int, float)):
                date = datetime.datetime.utcfromtimestamp(created / 1000).strftime("%Y-%m-%d")
            out.append({
                "titre": j.get("text", "?"),
                "lieu": cat.get("location", "Non spécifié"),
                "date": date,
                "lien": j.get("hostedUrl", ""),
            })
        return out

    def _smartrecruiters(self, url: str):
        # company = 1er segment de chemin après le host smartrecruiters
        apres = url.split("smartrecruiters.com/")[-1]
        company = apres.split("/")[0].split("?")[0]
        r = requests.get(
            f"https://api.smartrecruiters.com/v1/companies/{company}/postings?limit=100",
            timeout=20,
        )
        r.raise_for_status()
        out = []
        for j in r.json().get("content", []):
            loc = j.get("location") or {}
            ville = loc.get("city") or ""
            pays = loc.get("country") or ""
            lieu = ", ".join(p for p in (ville, pays) if p) or "Non spécifié"
            if loc.get("remote"):
                lieu = (lieu + " (remote)").strip()
            pid = j.get("id", "")
            out.append({
                "titre": j.get("name", "?"),
                "lieu": lieu,
                "date": (j.get("releasedDate") or "Non spécifié")[:10],
                "lien": f"https://jobs.smartrecruiters.com/{company}/{pid}",
            })
        return out

    def _workday(self, url: str):
        # URL type : https://{tenant}.wdX.myworkdayjobs.com/{locale?}/{site}
        sans_proto = url.split("://", 1)[-1]
        host = sans_proto.split("/")[0]
        tenant = host.split(".")[0]
        segments = [s for s in sans_proto.split("/")[1:] if s]
        # On ignore un éventuel segment de langue type 'en-US' / 'fr-FR'
        segments = [s for s in segments if not _est_locale(s)]
        if not segments:
            raise ValueError("site Workday introuvable dans l'URL")
        site = segments[-1].split("?")[0]
        endpoint = f"https://{host}/wday/cxs/{tenant}/{site}/jobs"
        payload = {"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": ""}
        r = requests.post(endpoint, json=payload, timeout=20,
                          headers={"Accept": "application/json"})
        r.raise_for_status()
        base = f"https://{host}"
        out = []
        for j in r.json().get("jobPostings", []):
            chemin = j.get("externalPath", "")
            out.append({
                "titre": j.get("title", "?"),
                "lieu": j.get("locationsText", "Non spécifié"),
                "date": j.get("postedOn", "Non spécifié"),
                "lien": base + chemin if chemin else url,
            })
        return out


# Le sourceur a la recherche (+ scraping) ; le chercheur a la recherche + l'outil
# carrière qui lit directement les offres sur Greenhouse/Lever.
outils_recherche = [
    SerperDevTool(),
    ScrapeWebsiteTool(),
]
outils_chercheur = [
    SerperDevTool(),
]
outils_offres = [
    SerperDevTool(),
    OffresCarriereTool(),
]

# 3. On définit les agents
sourceur = Agent(
    role="Sourceur d'entreprises françaises",
    goal="Recenser une liste d'au moins 200 entreprises qui recrutent en France, avec l'URL de leur page carrière ou de leur plateforme ATS.",
    backstory=(
        "Tu es un expert du marché de l'emploi tech français. Tu connais les entreprises "
        "(ESN, éditeurs, scale-ups, grands groupes) qui recrutent en France et tu sais "
        "retrouver leurs pages carrière officielles ou leurs espaces ATS."
    ),
    tools=outils_chercheur,  # search-only : pas de scraping (évite d'épuiser le budget)
    llm=mon_llm,
    max_iter=60,  # Volume élevé d'entreprises demandé -> marge large
    verbose=True
)

chercheur = Agent(
    role="Chercheur Senior sur le Web",
    goal="Trouver les offres d'emploi les plus récentes et pertinentes sur le sujet demandé.",
    backstory="Tu es un expert de la recherche d'informations. Tu sais fouiller le web pour dénicher les offres fraîches et fiables.",
    tools=outils_offres,
    llm=mon_llm,
    max_iter=40,  # Marge large : 1 recherche par entreprise, sans scraping
    verbose=True
)

redacteur = Agent(
    role="Rédacteur Professionnel",
    goal="Prendre les informations brutes du chercheur et les présenter sous forme d'un tableau d'offres clair en français.",
    backstory="Tu es un écrivain talentueux. Tu sais synthétiser des données complexes en un rapport agréable à lire et percutant.",
    llm=mon_llm,
    verbose=True
)

# 4. On définit les tâches à accomplir
# Le sujet peut être passé en argument de ligne de commande, sinon valeur par défaut.
if len(sys.argv) > 1:
    sujet = " ".join(sys.argv[1:])
else:
    sujet = "Offres d'emploi en DevOps ou DevSecOps ou ingénieur Cloud AWS ou SysOps, GenIA, IAM, solution architect, developpeur,CloudOps, dataOps, relative a aws"

tache_sourcing = Task(
    description=(
        "Étape 1 : recense AU MOINS 200 entreprises distinctes qui recrutent EN FRANCE "
        f"sur des profils liés à : {sujet}.\n\n"
        "Pour chaque entreprise, fournis : le nom de l'entreprise et l'URL de sa page "
        "carrière officielle OU de sa plateforme ATS (Greenhouse, Lever, Workday, "
        "SmartRecruiters, Ashby, Teamtailor, Recruitee, etc.).\n\n"
        "Vise des entreprises présentes en France (ESN, éditeurs de logiciels, scale-ups, "
        "grands groupes, startups tech).\n\n"
        "MÉTHODE EFFICACE (pour ne pas épuiser ton budget d'itérations) :\n"
        "  - Fais des recherches LARGES : chaque recherche Serper renvoie ~10 résultats, "
        "extrais-en plusieurs entreprises d'un coup.\n"
        "  - Tu n'as PAS d'outil de scraping : prends le nom et l'URL directement dans les "
        "résultats de recherche (titre + lien).\n"
        "  - Varie les requêtes pour accumuler des entreprises distinctes, par exemple :\n"
        '      * site:jobs.lever.co DevOps France\n'
        '      * site:boards.greenhouse.io DevOps France\n'
        '      * site:smartrecruiters.com DevOps France\n'
        '      * "ESN" OR "scale-up" tech "carrières" DevOps Cloud France\n'
        "  - Ne relance pas plusieurs fois la même recherche.\n\n"
        "RÈGLE : pas de joboards/agrégateurs (Indeed, LinkedIn, Glassdoor, Welcome to the "
        "Jungle, HelloWork...). Uniquement des pages d'entreprises ou des ATS.\n"
        "Dès que tu as réuni assez d'entreprises distinctes, ARRÊTE-TOI et rends ta réponse "
        "finale en TEXTE (liste numérotée). Ne lance plus aucun outil ensuite."
    ),
    expected_output=(
        "Une liste numérotée d'au moins 150 entreprises recrutant en France, chacune avec "
        "son nom et l'URL de sa page carrière ou de son ATS."
    ),
    guardrail=(" Rejette le résultat si : (1) une offre provient des entreprise suivantes: wavestone, Sopra Steria, devoteam"),
    agent=sourceur,
)

tache_recherche = Task(
    description=(
        "Étape 2 : à partir de la liste d'entreprises fournie par le sourceur, trouve des "
        f"offres d'emploi RÉELLES et UNIQUES, basées EN FRANCE, concernant : {sujet}.\n\n"
        "Contraintes :\n"
        "  - Offres localisées en France UNIQUEMENT (Paris, Lyon, Toulouse, Lille, Nantes, "
        "Bordeaux, remote France, etc.). Écarte les offres hors France.\n"
        "  - Chaque offre doit être UNIQUE : pas de doublon (même poste + même entreprise).\n"
        "  - Source = page carrière de l'entreprise ou ATS. AUCUN joboard/agrégateur.\n\n"
        "MÉTHODE (privilégie les données structurées) :\n"
        "  - Pour CHAQUE entreprise dont l'URL est un board Greenhouse "
        "(boards.greenhouse.io/...), Lever (jobs.lever.co/...), SmartRecruiters "
        "(smartrecruiters.com/...) ou Workday (...myworkdayjobs.com/...), utilise EN PRIORITÉ "
        "l'outil 'offres_site_carriere' en lui passant cette URL et mots_cles='DevOps' (ou le "
        "métier ciblé). Il renvoie directement les offres avec leur localisation et leur date.\n"
        "  - Si l'outil indique qu'il n'y a pas d'API publique (autre ATS, site maison), NE "
        "NÉGLIGE PAS l'entreprise : fais UNE recherche web ciblée (SerperDevTool), du type "
        "'<entreprise> DevOps Cloud France site:<son_domaine>'.\n"
        "  - À partir des résultats, ne garde que les offres dont la localisation est en France.\n"
        "  - Ne traite pas deux fois la même entreprise.\n\n"
        "Dès que tu as réuni environ 150 offres uniques en France (ou moins si tu épuises la "
        "liste), ARRÊTE-TOI et rédige ta réponse finale en TEXTE (liste des offres). Ne lance "
        "plus aucun outil après ça.\n\n"
        "Pour chaque offre, note : le poste, l'entreprise, le lieu (ville/région en France), "
        "la date si dispo (sinon 'Non spécifié') et le lien direct."
    ),
    expected_output=(
        "Un compte-rendu brut d'offres UNIQUES basées en France (pages carrière ou ATS), "
        "avec pour chacune : poste, entreprise, lieu (France), date et lien direct."
    ),
    agent=chercheur,
    context=[tache_sourcing],  # Le chercheur part de la liste d'entreprises
    guardrail=(
        "Rejette le résultat UNIQUEMENT si une ou plusieurs offres proviennent d'un "
        "joboard/agrégateur (Indeed, LinkedIn, Glassdoor, Welcome to the Jungle, HelloWork, "
        "Wellfound, Monster, etc.) : les offres doivent venir de pages carrière d'entreprises "
        "ou d'ATS (Greenhouse, Lever, Workday, SmartRecruiters, Ashby, Teamtailor). "
        "N'applique AUCUN autre critère de rejet : les doublons et le filtrage France seront "
        "traités aux étapes suivantes. Sois tolérant et accepte le résultat s'il respecte "
        "cette seule règle anti-joboard."
    )
)

tache_redaction = Task(
    description=(
        "En te basant sur la liste filtrée, présente les offres "
        "dans un tableau Markdown clair et structuré, en français.\n\n"
        "AVANT de rédiger, NETTOIE la liste :\n"
        "  - Supprime les doublons (même poste + même entreprise) : garde une seule ligne.\n"
        "  - Ne conserve que les offres en France. Accepte une localisation ville (Paris, "
        "Lyon...), région (Île-de-France...), 'France' ou 'Remote France'. Écarte les offres "
        "clairement hors France.\n"
        "  - Si une date n'est pas connue, mets simplement 'Non spécifié'."
    ),
    expected_output=(
        "Un tableau Markdown avec les colonnes : Poste | Entreprise | Lieu (France) | Date | Lien. "
        "Uniquement des offres intermediaire uniques localisées en France. "
        "Suivi d'une courte synthèse des tendances observées."
    ),
    agent=redacteur,
    context=[tache_recherche],   # Le rédacteur reçoit directement les offres du chercheur
)

# 5. On lance l'équipage !
mon_equipage = Crew(
    agents=[sourceur, chercheur, redacteur],
    tasks=[tache_sourcing, tache_recherche, tache_redaction],
    process=Process.sequential  # sourceur -> chercheur -> rédacteur
)

print("### Lancement du travail des agents... ###")

CHEMIN_RESULTAT = "resultat.md"


def _extraire_urls(texte):
    """Toutes les URLs présentes dans un texte (sert à repérer les offres déjà connues)."""
    import re
    return set(re.findall(r"https?://[^\s\)\|]+", texte))


def enregistrer_nouvelles_offres(resultat_md, chemin=CHEMIN_RESULTAT):
    """Ajoute (sans écraser) au fichier les offres qui n'y figurent pas déjà.
    Déduplication par URL d'offre. Ajoute une colonne 'Postulé ?' avec une case [ ]."""
    import os
    import re
    import datetime

    existant = ""
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            existant = f.read()
    urls_connues = _extraire_urls(existant)

    nouvelles_lignes = []
    for ligne in str(resultat_md).splitlines():
        l = ligne.strip()
        # On ne garde que les lignes de tableau qui contiennent un lien d'offre.
        if not l.startswith("|") or "http" not in l:
            continue
        urls = re.findall(r"https?://[^\s\)\|]+", l)
        if not urls or any(u in urls_connues for u in urls):
            continue
        urls_connues.update(urls)  # évite les doublons à l'intérieur du même run
        # On préfixe une colonne case à cocher "Postulé ?" -> [ ]
        nouvelles_lignes.append("| [ ] " + l[1:])

    if not nouvelles_lignes:
        print("Aucune nouvelle offre : toutes celles trouvées sont déjà dans resultat.md.")
        return 0

    horodatage = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    entete = (
        "| Postulé ? | Poste | Entreprise | Lieu | Date | Lien |\n"
        "|-----------|-------|------------|------|------|------|\n"
    )
    bloc = f"\n## Offres ajoutées le {horodatage}\n\n{entete}" + "\n".join(nouvelles_lignes) + "\n"

    mode = "a" if existant else "w"
    with open(chemin, mode, encoding="utf-8") as f:
        if not existant:
            f.write("# Offres d'emploi collectées\n")
            f.write("_Coche la case 'Postulé ?' (`[x]`) quand tu as candidaté._\n")
        f.write(bloc)

    print(f"{len(nouvelles_lignes)} nouvelle(s) offre(s) ajoutée(s) à {chemin}.")
    return len(nouvelles_lignes)


def lancer_avec_retries(equipage, tentatives=4, attente=15):
    """Lance le crew en réessayant sur les erreurs temporaires (503, surcharge,
    quota momentané). Ces erreurs viennent des serveurs du modèle, pas du code."""
    erreurs_transitoires = ("503", "unavailable", "overloaded", "high demand",
                            "rate limit", "resource_exhausted", "throttl")
    # Erreurs permanentes (config/accès) : inutile de réessayer.
    erreurs_permanentes = ("not found", "use case", "resourcenotfound",
                           "accessdenied", "access denied", "invalid",
                           "does not support")
    for tentative in range(1, tentatives + 1):
        try:
            return equipage.kickoff()
        except Exception as erreur:
            message = str(erreur).lower()
            if any(motif in message for motif in erreurs_permanentes):
                raise  # problème de config/accès -> on arrête tout de suite
            est_transitoire = any(motif in message for motif in erreurs_transitoires)
            if est_transitoire and tentative < tentatives:
                print(f"\n[Erreur temporaire du modèle, tentative {tentative}/{tentatives}] "
                      f"Nouvel essai dans {attente}s...")
                time.sleep(attente)
                continue
            raise


try:
    resultat = lancer_avec_retries(mon_equipage)
except Exception as erreur:
    print("\n### ERREUR PENDANT L'EXÉCUTION ###")
    print(f"Détail : {erreur}")
    print(
        "\nPistes :\n"
        "  - Erreur 503 / 'high demand' : surcharge temporaire de Gemini, relance plus tard "
        "ou essaie MODEL_NAME=gemini/gemini-2.5-flash-lite dans .env\n"
        "  - Repli local : vide GEMINI_API_KEY dans .env pour utiliser Ollama (llama3.1)\n"
        "  - Vérifie que ta clé SERPER_API_KEY est valide dans .env"
    )
    sys.exit(1)

print("\n### RÉSULTAT FINAL ###\n")
print(resultat)

# Ajout incrémental + déduplication + case à cocher dans resultat.md
enregistrer_nouvelles_offres(resultat)
