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

# 2. Les outils du chercheur.
# - SerperDevTool : recherche web via l'API Google Serper (gère les opérateurs site:, etc.)
# - ScrapeWebsiteTool : extrait le contenu texte d'une page web
outils_recherche = [
    SerperDevTool(),
    ScrapeWebsiteTool(),
]

# 3. On définit les agents
chercheur = Agent(
    role="Chercheur Senior sur le Web",
    goal="Trouver les offres d'emploi les plus récentes et pertinentes sur le sujet demandé.",
    backstory="Tu es un expert de la recherche d'informations. Tu sais fouiller le web pour dénicher les offres fraîches et fiables.",
    tools=outils_recherche,
    llm=mon_llm,
    max_iter=10,  # Évite que l'agent boucle indéfiniment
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
    sujet = "Offres d'emploi en DevOps, DevSecOps ou Cloud AWS"

tache_recherche = Task(
    description=(
        f"Recherche sur internet des liens d'offres d'emploi récentes concernant : {sujet}.\n\n"
        "RÈGLE ABSOLUE : ne propose AUCUNE offre provenant de joboards/agrégateurs "
        "(Indeed, LinkedIn, Glassdoor, Welcome to the Jungle, HelloWork, Wellfound, "
        "Freelance-Informatique, etc.). Ces résultats seront rejetés.\n\n"
        "Cible UNIQUEMENT les pages carrière des entreprises et les plateformes ATS "
        "(Greenhouse, Lever, Workday, SmartRecruiters, Ashby, Teamtailor).\n\n"
        "IMPORTANT : effectue UNE SEULE recherche à la fois (un seul appel d'outil par étape), "
        "puis analyse le résultat avant la recherche suivante. Ne groupe jamais plusieurs "
        "requêtes dans un même appel.\n\n"
        "Exemples de requêtes utiles (à essayer une par une) :\n"
        '  - site:boards.greenhouse.io "DevOps"\n'
        '  - site:jobs.lever.co "DevSecOps"\n'
        '  - intitle:DevOps "carrieres" -site:indeed.fr -site:linkedin.com\n\n'
        "Pour chaque offre retenue, note : le poste, l'entreprise, le lieu, la date et le lien direct."
    ),
    expected_output=(
        "Un compte-rendu brut des offres trouvées (uniquement pages carrière d'entreprises "
        "ou ATS), avec pour chacune : poste, entreprise, lieu, date et lien direct."
    ),
    agent=chercheur,
    guardrail=(
        "Rejette le résultat s'il contient la moindre offre provenant d'un joboard ou "
        "agrégateur (Indeed, LinkedIn, Glassdoor, Welcome to the Jungle, HelloWork, "
        "Wellfound, Freelance-Informatique, Monster, etc.). "
        "N'accepte que des offres hébergées sur le site carrière d'une entreprise ou "
        "sur une plateforme ATS (Greenhouse, Lever, Workday, SmartRecruiters, Ashby, Teamtailor)."
    )
)

tache_redaction = Task(
    description=(
        "En te basant sur le rapport du chercheur, présente les offres dans un tableau Markdown "
        "clair et structuré, en français."
    ),
    expected_output=(
        "Un tableau Markdown avec les colonnes : Poste | Entreprise | Lieu | Date | Lien. "
        "Suivi d'une courte synthèse des tendances observées."
    ),
    agent=redacteur,
    context=[tache_recherche],   # Le rédacteur reçoit le résultat de la recherche
    output_file="resultat.md"    # Le résultat final est sauvegardé sur disque
)

# 5. On lance l'équipage !
mon_equipage = Crew(
    agents=[chercheur, redacteur],
    tasks=[tache_recherche, tache_redaction],
    process=Process.sequential  # Le chercheur travaille d'abord, le rédacteur ensuite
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
