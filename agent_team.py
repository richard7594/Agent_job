import os
import sys
import time

from dotenv import load_dotenv

from crewai import Agent, Crew, Process, Task, LLM
from crewai_tools import ScrapeWebsiteTool, SerperDevTool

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
# Le sourceur a les deux ; le chercheur n'a QUE la recherche (le scraping épuisait
# son budget d'itérations, et les snippets Serper suffisent pour la localisation).
outils_recherche = [
    SerperDevTool(),
    ScrapeWebsiteTool(),
]
outils_chercheur = [
    SerperDevTool(),
]

# 3. On définit les agents
sourceur = Agent(
    role="Sourceur d'entreprises françaises",
    goal="Recenser une liste d'au moins 20 entreprises qui recrutent en France, avec l'URL de leur page carrière ou de leur plateforme ATS.",
    backstory=(
        "Tu es un expert du marché de l'emploi tech français. Tu connais les entreprises "
        "(ESN, éditeurs, scale-ups, grands groupes) qui recrutent en France et tu sais "
        "retrouver leurs pages carrière officielles ou leurs espaces ATS."
    ),
    tools=outils_recherche,
    llm=mon_llm,
    max_iter=25,
    verbose=True
)

chercheur = Agent(
    role="Chercheur Senior sur le Web",
    goal="Trouver les offres d'emploi les plus récentes et pertinentes sur le sujet demandé.",
    backstory="Tu es un expert de la recherche d'informations. Tu sais fouiller le web pour dénicher les offres fraîches et fiables.",
    tools=outils_chercheur,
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
    sujet = "Offres d'emploi en DevOps ou DevSecOps ou Cloud AWS ou SysOps, relative a aws"

tache_sourcing = Task(
    description=(
        "Étape 1 : recense AU MOINS 20 entreprises distinctes qui recrutent EN FRANCE "
        f"sur des profils liés à : {sujet}.\n\n"
        "Pour chaque entreprise, fournis : le nom de l'entreprise et l'URL de sa page "
        "carrière officielle OU de sa plateforme ATS (Greenhouse, Lever, Workday, "
        "SmartRecruiters, Ashby, Teamtailor, Recruitee, etc.).\n\n"
        "Vise des entreprises présentes en France (ESN, éditeurs de logiciels, scale-ups, "
        "grands groupes, startups tech). Utilise des recherches ciblées, par exemple :\n"
        '  - "carrières" OR "nous recrutons" entreprise tech France\n'
        '  - site:jobs.lever.co France\n'
        '  - site:boards.greenhouse.io France\n'
        '  - site:smartrecruiters.com France\n\n'
        "RÈGLE : pas de joboards/agrégateurs (Indeed, LinkedIn, Glassdoor, Welcome to the "
        "Jungle, HelloWork...). Uniquement des pages d'entreprises ou des ATS.\n"
        "Effectue UNE recherche à la fois et arrête-toi dès que tu as au moins 20 entreprises."
    ),
    expected_output=(
        "Une liste numérotée d'au moins 20 entreprises recrutant en France, chacune avec "
        "son nom et l'URL de sa page carrière ou de son ATS."
    ),
    guardrail=(" Rejette le résultat si : (1) une offre provient des entreprise suivantes: Sopra Steria, devoteam"),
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
        "MÉTHODE STRICTE (pour ne pas épuiser ton budget) :\n"
        "  - Fais UNE seule recherche par entreprise (un appel d'outil à la fois), du type "
        "'<entreprise> DevOps Cloud AWS France site:<son_ats>'.\n"
        "  - Tu n'as PAS d'outil de scraping : appuie-toi uniquement sur le titre et l'extrait "
        "(snippet) renvoyés par la recherche. La ville y figure souvent (ex. 'Paris', 'Lyon', "
        "'Île-de-France'). Si la localisation France n'est pas visible dans le snippet, écarte "
        "l'offre par prudence.\n"
        "  - Ne refais pas plusieurs recherches sur la même entreprise.\n\n"
        "Dès que tu as réuni environ 12 offres uniques en France, ARRÊTE-TOI immédiatement et "
        "rédige ta réponse finale en TEXTE (liste des offres). Ne lance plus aucun outil après ça.\n\n"
        "Pour chaque offre, note : le poste, l'entreprise, le lieu (ville en France), la date "
        "si dispo (sinon 'Non spécifié') et le lien direct."
    ),
    expected_output=(
        "Un compte-rendu brut d'offres UNIQUES basées en France (pages carrière ou ATS), "
        "avec pour chacune : poste, entreprise, lieu (France), date et lien direct."
    ),
    agent=chercheur,
    context=[tache_sourcing],  # Le chercheur part de la liste d'entreprises
    guardrail=(
        "Rejette le résultat si : (1) une offre provient d'un joboard/agrégateur "
        "(Indeed, LinkedIn, Glassdoor, Welcome to the Jungle, HelloWork, Wellfound, etc.), "
        "OU (2) une offre n'est pas localisée en France, OU (3) il y a des doublons "
        "(même poste et même entreprise). "
        "N'accepte que des offres uniques, en France, hébergées sur un site carrière "
        "d'entreprise ou un ATS (Greenhouse, Lever, Workday, SmartRecruiters, Ashby, Teamtailor)."
    )
)

tache_redaction = Task(
    description=(
        "En te basant sur le rapport du chercheur, présente les offres UNIQUES basées en "
        "France dans un tableau Markdown clair et structuré, en français. "
        "Supprime tout doublon éventuel (même poste + même entreprise)."
    ),
    expected_output=(
        "Un tableau Markdown avec les colonnes : Poste | Entreprise | Lieu (France) | Date | Lien. "
        "Uniquement des offres uniques localisées en France. "
        "Suivi d'une courte synthèse des tendances observées."
    ),
    agent=redacteur,
    context=[tache_recherche],   # Le rédacteur reçoit le résultat de la recherche
    output_file="resultat.md"    # Le résultat final est sauvegardé sur disque
)

# 5. On lance l'équipage !
mon_equipage = Crew(
    agents=[sourceur, chercheur, redacteur],
    tasks=[tache_sourcing, tache_recherche, tache_redaction],
    process=Process.sequential  # sourceur -> chercheur -> rédacteur
)

print("### Lancement du travail des agents... ###")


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

print("\n### RÉSULTAT FINAL (également enregistré dans resultat.md) ###\n")
print(resultat)
