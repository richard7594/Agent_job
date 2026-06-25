"""Liste les modèles et profils d'inférence Bedrock disponibles dans ta région.

Usage : python list_bedrock.py
Prérequis : des identifiants AWS classiques (access key/secret) configurés,
soit dans .env, soit via `aws configure`. La clé API Bedrock (bearer token)
ne permet PAS de lister (elle ne sert qu'à invoquer un modèle).
"""
import os

from dotenv import load_dotenv

load_dotenv()

region = os.getenv("AWS_REGION_NAME", "eu-west-1")

try:
    import boto3
except ImportError:
    raise SystemExit("boto3 manquant : lance d'abord  pip install -r requirements.txt")

try:
    client = boto3.client("bedrock", region_name=region)
except Exception as e:
    raise SystemExit(f"Impossible de créer le client Bedrock : {e}")

print(f"\n=== Profils d'inférence disponibles en {region} ===")
try:
    profils = client.list_inference_profiles().get("inferenceProfileSummaries", [])
    if not profils:
        print("(aucun)")
    for p in profils:
        print(f"  bedrock/{p['inferenceProfileId']}    [{p.get('status', '?')}]")
except Exception as e:
    print(f"Erreur listing profils : {e}")

print(f"\n=== Modèles 'on-demand' (ON_DEMAND) en {region} ===")
try:
    modeles = client.list_foundation_models().get("modelSummaries", [])
    for m in modeles:
        modes = m.get("inferenceTypesSupported", [])
        if "ON_DEMAND" in modes:
            print(f"  bedrock/{m['modelId']}")
except Exception as e:
    print(f"Erreur listing modèles : {e}")

print(
    "\nCopie l'ID voulu (en gardant le préfixe 'bedrock/') dans BEDROCK_MODEL du .env.\n"
    "Les modèles récents (Nova, Claude 3.5+) ne sont PAS en on-demand : prends un\n"
    "profil d'inférence de la première liste."
)
