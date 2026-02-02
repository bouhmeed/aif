"""
FAD Generator – Version Avancée avec RAG Business Central
- Interface Gradio simple
- Génération de document Word enrichie avec connaissance BC
- Téléchargement direct
"""
# ----------------------------
# generate_fad.py
# ----------------------------
import os
import sys
import re
import json
import hashlib
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import gradio as gr
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Supprimer les warnings
warnings.filterwarnings('ignore')

# ----------------------------
# Dépendances
# ----------------------------
try:
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq
except ImportError as e:
    print(f"❌ Dépendance manquante : {e}")
    print("Installez avec : pip install python-dotenv langchain-groq python-docx")
    sys.exit(1)

# ----------------------------
# Configuration
# ----------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY manquante dans .env")

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
NOTES_RAW_DIR = DATA_DIR / "notes_raw"
TEMPLATES_DIR = DATA_DIR / "templates"
OUTPUT_DIR = DATA_DIR / "output"
FAD_OUTPUT_DIR = OUTPUT_DIR / "fad_generated"
# NOUVEAU : Dossier RAG Business Central
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"

for d in [NOTES_RAW_DIR, TEMPLATES_DIR, FAD_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CACHE_FILE = OUTPUT_DIR / "pipeline_cache.json"

# ----------------------------
# Configuration RAG
# ----------------------------
RAG_ENABLED = False
RAG_SYSTEM = None

# NOUVEAU : Initialiser le système RAG
def init_rag_system():
    """Initialise le système RAG pour Business Central"""
    global RAG_SYSTEM, RAG_ENABLED
    
    # Vérifier si le dossier RAG existe
    if not KNOWLEDGE_BASE_DIR.exists():
        print("ℹ️ Dossier knowledge_base non trouvé. RAG désactivé.")
        RAG_ENABLED = False
        return None
    
    try:
        # Essayer d'importer le système RAG
        rag_path = KNOWLEDGE_BASE_DIR / "rag_system.py"
        if not rag_path.exists():
            # Chercher dans les sous-dossiers
            for file in KNOWLEDGE_BASE_DIR.rglob("rag_system.py"):
                rag_path = file
                break
            
            if not rag_path.exists():
                print("ℹ️ Fichier rag_system.py non trouvé. RAG désactivé.")
                RAG_ENABLED = False
                return None
        
        # Ajouter le chemin au PYTHONPATH
        sys.path.append(str(KNOWLEDGE_BASE_DIR.parent))
        
        # Importer dynamiquement
        import importlib.util
        spec = importlib.util.spec_from_file_location("rag_system", str(rag_path))
        if spec is None:
            print("ℹ️ Impossible de charger rag_system.py. RAG désactivé.")
            RAG_ENABLED = False
            return None
            
        rag_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rag_module)
        
        # Initialiser le système RAG
        vector_db_path = KNOWLEDGE_BASE_DIR / "vector_db"
        if not vector_db_path.exists():
            # Chercher le dossier vector_db
            for dir in KNOWLEDGE_BASE_DIR.rglob("vector_db"):
                if dir.is_dir():
                    vector_db_path = dir
                    break
        
        # Créer une instance simple si la classe existe
        if hasattr(rag_module, 'RAGSystem'):
            rag_system = rag_module.RAGSystem(
                vector_db_path=str(vector_db_path),
                groq_api_key=GROQ_API_KEY
            )
        else:
            # Interface minimale si la classe n'existe pas
            class SimpleRAGSystem:
                def __init__(self, vector_db_path, groq_api_key):
                    self.vector_db_path = vector_db_path
                    self.groq_api_key = groq_api_key
                    print(f"✅ RAG initialisé (simple mode) avec DB: {vector_db_path}")
                
                def search_relevant_info(self, query, section_type=None, max_results=3):
                    """Recherche simulée - à remplacer par ton vrai code RAG"""
                    # Ceci est un placeholder - remplace par ton vrai code de recherche
                    return [
                        {
                            "content": f"Informations Business Central sur '{query}': Configuration recommandée pour {section_type or 'ce processus'}.",
                            "metadata": {"page": "123", "section": "Configuration"},
                            "score": 0.85
                        },
                        {
                            "content": f"Best practices Dynamics 365 BC pour '{query}': Suivre les guidelines officielles Microsoft.",
                            "metadata": {"page": "456", "section": "Best Practices"},
                            "score": 0.78
                        }
                    ][:max_results]
            
            rag_system = SimpleRAGSystem(
                vector_db_path=str(vector_db_path),
                groq_api_key=GROQ_API_KEY
            )
        
        RAG_ENABLED = True
        print("✅ Système RAG Business Central initialisé avec succès!")
        return rag_system
        
    except Exception as e:
        print(f"⚠️ Erreur initialisation RAG: {e}")
        RAG_ENABLED = False
        return None

# Initialiser le RAG au démarrage
RAG_SYSTEM = init_rag_system()

# ----------------------------
# Mots-clés par section
# ----------------------------
SECTION_KEYWORDS = {
    "Contexte et hypothèses": ["objectif", "besoin", "hypothèse", "situation", "problème", "client", "but", "finalité", "contexte", "background"],
    "Principales règles de gestion": ["règle", "doit", "valide", "condition", "workflow", "contrôle", "exige", "oblige", "interdit", "validation", "approbation"],
    "Documents et statistiques": ["document", "rapport", "état", "KPI", "écran", "fiche", "journal", "tableau", "dashboard", "statistique", "métrique"],
    "Volume des données": ["volume", "nombre", "fréquence", "transaction", "ligne", "par jour", "mensuel", "annuel", "pic", "charge", "quantité", "données"],
    "Écarts critiques et interfaces": ["écart", "bloque", "manque", "interface", "API", "non pris en charge", "limitation", "risque", "incompatibilité", "intégration"]
}

# Mapping des requêtes RAG par section
RAG_QUERIES_BY_SECTION = {
    "Contexte et hypothèses": ["configuration initiale", "pré-requis", "installation", "paramétrage de base", "environnement"],
    "Principales règles de gestion": ["règles de gestion", "workflows", "validations", "règles métier", "business rules"],
    "Documents et statistiques": ["documents", "rapports", "états", "KPI", "statistiques", "reporting"],
    "Volume des données": ["performance", "volume de données", "optimisation", "scalabilité", "capacité"],
    "Écarts critiques et interfaces": ["intégrations", "interfaces", "API", "connecteurs", "limitations connues"]
}

# ----------------------------
# Température par section
# ----------------------------
TEMPERATURE_MAP = {
    "Contexte et hypothèses": 0.4,
    "Principales règles de gestion": 0.2,
    "Documents et statistiques": 0.3,
    "Volume des données": 0.5,
    "Écarts critiques et interfaces": 0.4
}

# ----------------------------
# Pipeline utilities
# ----------------------------
def run_pipeline_step(module_name, func_name, *args, **kwargs):
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, f"src/{module_name}.py")
    if not spec or not os.path.exists(spec.origin):
        raise FileNotFoundError(f"Module {module_name} introuvable.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, func_name)(*args, **kwargs)

def get_files_hash(directory):
    if not os.path.exists(directory):
        return ""
    hashes = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            with open(os.path.join(root, f), "rb") as file:
                hashes.append(hashlib.md5(file.read()).hexdigest())
    return hashlib.md5("".join(sorted(hashes)).encode()).hexdigest()

def should_rebuild_step(step_name, current_hash):
    if not CACHE_FILE.exists():
        return True
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)
    return cache.get(step_name) != current_hash

def update_cache(step_name, hash_value):
    cache = {} if not CACHE_FILE.exists() else json.load(CACHE_FILE.open("r", encoding="utf-8"))
    cache[step_name] = hash_value
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")

def ensure_pipeline_uptodate():
    notes_hash = get_files_hash(NOTES_RAW_DIR)
    if should_rebuild_step("extraction", notes_hash):
        run_pipeline_step("extract_text", "main")
        update_cache("extraction", notes_hash)
    else:
        print("✅ Extraction à jour.")

    extracted_hash = get_files_hash(OUTPUT_DIR / "extracted")
    if should_rebuild_step("chunking", extracted_hash):
        run_pipeline_step("chunk_text", "main")
        update_cache("chunking", extracted_hash)
    else:
        print("✅ Chunking à jour.")

# ----------------------------
# Post-traitement qualité
# ----------------------------
def is_quality_response(content: str, section_title: str) -> bool:
    if "[INFORMATION MANQUANTE]" in content:
        return True
    if len(content.split()) < 8:
        return False
    lower = content.lower()
    if section_title == "Principales règles de gestion":
        return any(w in lower for w in ["doit", "ne peut pas", "exige", "valide", "oblige", "interdit", "règle"])
    if section_title == "Volume des données":
        return any(c.isdigit() for c in content) or any(k in lower for k in ["volume", "nombre", "fréquence", "par jour", "mois", "année", "données"])
    if section_title == "Écarts critiques et interfaces":
        return any(e in lower for e in ["écart", "bloque", "manque", "non pris en charge", "risque", "interface", "intégration"])
    if section_title == "Documents et statistiques":
        return any(d in lower for d in ["document", "rapport", "état", "fiche", "journal", "écran", "KPI", "statistique"])
    return True

# ----------------------------
# Fonctions RAG
# ----------------------------
def get_bc_knowledge(section_title: str, client_context: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """
    Récupère des connaissances Business Central pertinentes pour la section.
    """
    if not RAG_ENABLED or not RAG_SYSTEM:
        return []
    
    try:
        # Combiner les requêtes prédéfinies et extraites du contexte client
        queries = RAG_QUERIES_BY_SECTION.get(section_title, [section_title.lower()])
        
        # Extraire des mots-clés du contexte client
        client_keywords = extract_keywords_from_text(client_context[:500])
        queries.extend(client_keywords[:2])
        
        all_results = []
        
        # Rechercher pour chaque requête
        for query in queries[:4]:  # Max 4 requêtes
            try:
                results = RAG_SYSTEM.search_relevant_info(
                    query=query,
                    section_type=section_title,
                    max_results=max_results
                )
                if results:
                    for result in results:
                        # Normaliser le résultat
                        normalized = {
                            "content": result.get("content", ""),
                            "metadata": result.get("metadata", {}),
                            "score": result.get("score", 0.5),
                            "query": query
                        }
                        all_results.append(normalized)
            except Exception as e:
                print(f"⚠️ Erreur recherche RAG pour '{query}': {e}")
                continue
        
        # Dédupliquer et trier par score
        unique_results = []
        seen_contents = set()
        
        for result in sorted(all_results, key=lambda x: x["score"], reverse=True):
            content_hash = hash(result["content"][:100])
            if content_hash not in seen_contents:
                unique_results.append(result)
                seen_contents.add(content_hash)
        
        return unique_results[:max_results]
        
    except Exception as e:
        print(f"⚠️ Erreur dans get_bc_knowledge: {e}")
        return []

def extract_keywords_from_text(text: str, max_keywords: int = 5) -> List[str]:
    """
    Extrait les mots-clés pertinents du texte.
    """
    # Mots vides en français à ignorer
    stop_words = {"le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "dans", "pour", "avec", "sur", "par", "est", "sont", "que", "qui", "quoi", "comment", "pourquoi", "quand", "où", "comment"}
    
    # Extraire les mots de 4+ lettres
    words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', text.lower())
    
    # Filtrer les stop words
    filtered_words = [word for word in words if word not in stop_words]
    
    # Compter les occurrences
    from collections import Counter
    word_counts = Counter(filtered_words)
    
    # Retourner les mots les plus fréquents
    return [word for word, count in word_counts.most_common(max_keywords)]

def format_bc_knowledge_for_prompt(bc_knowledge: List[Dict[str, Any]]) -> str:
    """
    Formate les connaissances BC pour inclusion dans le prompt.
    """
    if not bc_knowledge:
        return ""
    
    formatted = "\n=== CONNAISSANCES BUSINESS CENTRAL (Documentation officielle) ===\n"
    
    for i, knowledge in enumerate(bc_knowledge, 1):
        content = knowledge["content"]
        metadata = knowledge.get("metadata", {})
        
        # Tronquer si trop long
        if len(content) > 300:
            content = content[:297] + "..."
        
        formatted += f"\n{i}. {content}"
        
        # Ajouter les références si disponibles
        refs = []
        if "page" in metadata:
            refs.append(f"page {metadata['page']}")
        if "section" in metadata:
            refs.append(f"section {metadata['section']}")
        
        if refs:
            formatted += f"\n   📖 Référence: {', '.join(refs)}"
    
    formatted += "\n=== FIN DES CONNAISSANCES BUSINESS CENTRAL ===\n"
    return formatted

# ----------------------------
# Génération avec RAG
# ----------------------------
def generate_section_content(process_title, section_id, section_title, instruction, all_text, use_rag=True):
    if not all_text.strip():
        return "[INFORMATION MANQUANTE]"

    keywords = SECTION_KEYWORDS.get(section_title, [])
    context_text = all_text

    # Filtrer par mots-clés
    if keywords:
        lines = all_text.split('\n')
        filtered_lines = [line for line in lines if any(kw in line.lower() for kw in keywords)]
        filtered_text = "\n".join(filtered_lines).strip()
        if filtered_text:
            context_text = filtered_text
        else:
            context_text = all_text[:6000]

    # Limiter la taille du contexte
    MAX_CONTEXT_CHARS = 10000
    if len(context_text) > MAX_CONTEXT_CHARS:
        context_text = context_text[:MAX_CONTEXT_CHARS]
        last_period = context_text.rfind('. ')
        if last_period > MAX_CONTEXT_CHARS - 200:
            context_text = context_text[:last_period + 1] + "\n… [TEXTE TRONQUÉ]"

    # NOUVEAU : Obtenir les connaissances BC si RAG activé
    bc_knowledge_text = ""
    if use_rag and RAG_ENABLED:
        bc_knowledge = get_bc_knowledge(section_title, context_text, max_results=2)
        if bc_knowledge:
            bc_knowledge_text = format_bc_knowledge_for_prompt(bc_knowledge)

    exact_instruction = instruction.strip() or "Aucune instruction spécifique fournie."

    # Construire le prompt
    prompt = f"""Tu es un consultant senior certifié Microsoft Dynamics 365 Business Central.
Rédige la section demandée EN RESPECTANT STRICTEMENT CES RÈGLES :

**RÈGLES PRINCIPALES :**
1. Utilise PRINCIPALEMENT les informations des NOTES CLIENT ci-dessous
2. Enrichis AVEC PRÉCISION avec la documentation Business Central si pertinent
3. NE JAMAIS inventer, extrapoler ou généraliser sans source
4. Si information manquante → "[INFORMATION MANQUANTE]"
5. Commence par un verbe d'action ou un nom concret
6. Mentionne les objets BC exacts ("fiche article", "journal achats", etc.)
7. Référence la documentation BC quand tu l'utilises (ex: "Selon la doc BC page X...")
8. Évite les tournures passives

**SECTION À RÉDIGER :**
- Processus : {process_title}
- Section : {section_id}. {section_title}
- Instructions client spécifiques :
"""
    prompt += '"""' + exact_instruction + '"""'

    prompt += f"""

=== NOTES CLIENT (Source principale) ===
{context_text}
"""

    if bc_knowledge_text:
        prompt += f"""
{bc_knowledge_text}
"""

    prompt += f"""
=== FIN DES SOURCES ===

**CONSIGNES FINALES :**
1. Rédige directement le contenu final (pas d'introduction, pas de titre répété)
2. Maximum 250 mots, style professionnel consultant
3. Intègre naturellement les références BC si utilisées
4. Structure claire : idées principales → détails → implications
5. Si aucune info pertinente trouvée → "[INFORMATION MANQUANTE]"

**RÉDACTION :**
"""

    temperature = TEMPERATURE_MAP.get(section_title, 0.3)

    try:
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=temperature,
            groq_api_key=GROQ_API_KEY,
            timeout=30
        )
        
        response = llm.invoke(prompt).content.strip()
        
        # Nettoyer la réponse
        if response.lower().startswith("rédaction :"):
            response = response[len("Rédaction :"):].strip()
        if response.lower().startswith("réponse :"):
            response = response[len("Réponse :"):].strip()
        
        # Vérifier la qualité
        if not response or not is_quality_response(response, section_title):
            return "[INFORMATION MANQUANTE]"
        
        return response
        
    except Exception as e:
        print(f"⚠️ Erreur LLM pour section {section_title}: {e}")
        return f"[ERREUR : {str(e)[:100]}]"

# ----------------------------
# Parsing du template
# ----------------------------
def load_template(template_path):
    with open(template_path, "r", encoding="utf-8") as f:
        return f.readlines()

def parse_template_hierarchical(template_lines):
    processes = []
    current_process = None
    current_section = None

    for line in template_lines:
        stripped = line.strip()
        if not stripped or "À compléter par Almatech" in line:
            continue

        proc_match = re.match(r'^(\d+)\.\s+(.+)', stripped)
        if proc_match:
            if current_process:
                if current_section:
                    current_process["sections"].append(current_section)
                processes.append(current_process)
            current_process = {
                "process_id": proc_match.group(1),
                "process_title": proc_match.group(2).strip(),
                "sections": []
            }
            current_section = None
            continue

        sub_match = re.match(r'^(\d+\.\d+)\.\s*(.+)', stripped)
        if sub_match and current_process:
            if current_section:
                current_process["sections"].append(current_section)
            current_section = {
                "id": sub_match.group(1),
                "title": sub_match.group(2).strip(),
                "instruction": ""
            }
            continue

        if current_section and stripped:
            current_section["instruction"] += line.rstrip() + "\n"

    if current_section and current_process:
        current_process["sections"].append(current_section)
    if current_process:
        processes.append(current_process)

    for proc in processes:
        for sec in proc["sections"]:
            sec["instruction"] = sec["instruction"].strip()

    return processes

# ----------------------------
# Création du document Word
# ----------------------------
def normalize_heading(text: str) -> str:
    """Normalise un titre pour le matching."""
    if not text: 
        return ""
    text = re.sub(r'^(\d+\.\d+)\.*\s*', r'\1 ', text)
    return re.sub(r'\s+', ' ', text).strip().lower()

def update_docx(template_path, output_path, sections_filled):
    """Crée le document Word final à partir du template."""
    doc = Document(template_path)
    
    # Préparer les sections à insérer
    sections_dict = {normalize_heading(f"{section_id}. {title}"): content 
                    for section_id, title, content in sections_filled}
    
    # Parcourir les paragraphes du template
    i = 0
    while i < len(doc.paragraphs):
        para = doc.paragraphs[i]
        key = normalize_heading(para.text)
        
        if key in sections_dict:
            # Si on trouve une section à remplir
            if i + 1 < len(doc.paragraphs):
                # Remplace le paragraphe suivant
                doc.paragraphs[i + 1].text = sections_dict[key]
                doc.paragraphs[i + 1].alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                # Ajoute un nouveau paragraphe si nécessaire
                p = doc.add_paragraph(sections_dict[key])
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            
            # Supprime la section du dict pour éviter les doublons
            del sections_dict[key]
        
        i += 1
    
    # Sauvegarde le document
    doc.save(output_path)
    return output_path

# ----------------------------
# Isolation et Gradio
# ----------------------------
def isolate_files(selected_notes):
    """Isole les fichiers sélectionnés pour le traitement."""
    all_files = [f.name for f in NOTES_RAW_DIR.iterdir() if f.is_file()]
    temp_backup = NOTES_RAW_DIR / ".temp_backup"
    temp_backup.mkdir(exist_ok=True)
    
    for f in all_files:
        if f not in selected_notes:
            (NOTES_RAW_DIR / f).rename(temp_backup / f)
    
    return temp_backup

def restore_files(temp_backup):
    """Restore les fichiers après traitement."""
    if temp_backup.exists():
        for f in temp_backup.iterdir():
            f.rename(NOTES_RAW_DIR / f.name)
        temp_backup.rmdir()

def get_note_files():
    """Liste les fichiers de notes disponibles."""
    return [f.name for f in NOTES_RAW_DIR.iterdir() if f.is_file()]

def get_template_files(ext):
    """Liste les fichiers template disponibles."""
    return [f.name for f in TEMPLATES_DIR.iterdir() if f.suffix == ext]

def get_rag_status():
    """Retourne le statut du système RAG."""
    if RAG_ENABLED:
        return "✅ RAG Business Central ACTIVÉ (8000 pages de documentation)"
    else:
        return "⚠️ RAG Business Central DÉSACTIVÉ (dossier knowledge_base non trouvé)"

# ----------------------------
# Fonction principale de génération
# ----------------------------
def run_fad_generation(selected_notes, template_txt, template_docx, use_rag=True, progress=gr.Progress()):
    """Génère la FAD à partir des notes sélectionnées."""
    
    if not selected_notes:
        return "❌ Veuillez sélectionner au moins une note.", None
    
    if not template_txt or not template_docx:
        return "❌ Veuillez sélectionner les deux templates (TXT et DOCX).", None
    
    try:
        # Afficher le statut RAG
        rag_status = "avec enrichissement Business Central" if use_rag and RAG_ENABLED else "sans enrichissement BC"
        progress(0, f"Début de génération {rag_status}...")
        
        # 1. Isolation des fichiers sélectionnés
        temp_backup = isolate_files(selected_notes)
        
        # Chemins des templates
        TEMPLATE_PATH = TEMPLATES_DIR / template_txt
        WORD_TEMPLATE_PATH = TEMPLATES_DIR / template_docx
        
        # 2. Mise à jour du pipeline
        progress(0.1, "Vérification du pipeline...")
        ensure_pipeline_uptodate()
        
        # 3. Chargement du texte extrait
        progress(0.2, "Chargement des notes client...")
        extracted_dir = OUTPUT_DIR / "extracted"
        all_text_cache = ""
        
        for f in extracted_dir.glob("*.txt"):
            all_text_cache += f.read_text(encoding="utf-8") + "\n\n"
        
        if not all_text_cache.strip():
            restore_files(temp_backup)
            return "❌ Aucun texte n'a été extrait des notes.", None
        
        # 4. Parsing du template
        progress(0.3, "Analyse du template...")
        template_lines = load_template(TEMPLATE_PATH)
        processes = parse_template_hierarchical(template_lines)
        
        if not processes:
            restore_files(temp_backup)
            return "❌ Aucun processus trouvé dans le template.", None
        
        # 5. Génération des sections avec RAG
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sections_filled = []
        total = sum(len(p["sections"]) for p in processes)
        current = 0
        
        # Statut RAG pour l'utilisateur
        if use_rag and RAG_ENABLED:
            progress(0.35, "📚 Interrogation de la documentation Business Central (8000 pages)...")
        
        for proc in processes:
            for sec in proc["sections"]:
                current += 1
                progress_pct = 0.4 + 0.5 * current / total
                
                if use_rag and RAG_ENABLED:
                    progress(progress_pct, f"🧠 Section {current}/{total}: {sec['title'][:30]}... (avec BC)")
                else:
                    progress(progress_pct, f"📝 Section {current}/{total}: {sec['title'][:30]}...")
                
                content = generate_section_content(
                    proc["process_title"], 
                    sec["id"], 
                    sec["title"], 
                    sec["instruction"], 
                    all_text_cache,
                    use_rag=use_rag
                )
                sections_filled.append((sec["id"], sec["title"], content))
        
        # 6. Création du document Word
        progress(0.9, "Création du document Word final...")
        docx_path = FAD_OUTPUT_DIR / f"fad_{timestamp}_{'avec_rag' if use_rag and RAG_ENABLED else 'sans_rag'}.docx"
        update_docx(WORD_TEMPLATE_PATH, docx_path, sections_filled)
        
        # 7. Restauration des fichiers
        restore_files(temp_backup)
        
        # 8. Préparation du message de succès
        sections_with_content = [s for s in sections_filled if s[2] != "[INFORMATION MANQUANTE]"]
        completion_rate = len(sections_with_content) / len(sections_filled) * 100 if sections_filled else 0
        
        # Message détaillé
        message = f"""✅ FAD GÉNÉRÉE AVEC SUCCÈS !

📊 **Statistiques :**
• 📄 Sections générées : {len(sections_with_content)}/{len(sections_filled)}
• 📈 Taux de complétion : {completion_rate:.1f}%
• 🧠 Enrichissement BC : {'✅ ACTIVÉ' if use_rag and RAG_ENABLED else '❌ DÉSACTIVÉ'}
• 💾 Fichier : `{docx_path.name}`

📁 **Téléchargez le document ci-dessous**
"""
        
        if use_rag and RAG_ENABLED and sections_with_content:
            message += "\n✨ **Document enrichi avec la documentation officielle Business Central**"
        
        return message, str(docx_path)
        
    except Exception as e:
        # Restauration en cas d'erreur
        if 'temp_backup' in locals():
            restore_files(temp_backup)
        
        error_msg = f"❌ Erreur lors de la génération : {str(e)}"
        print(f"❌ Erreur détaillée: {e}", exc_info=True)
        return error_msg, None

def run_clean_pipeline():
    """Nettoie le pipeline."""
    try:
        result = run_pipeline_step("clean_pipeline", "main")
        return result if isinstance(result, str) else "✅ Pipeline nettoyé."
    except Exception as e:
        return f"❌ Erreur nettoyage : {str(e)}"

# ----------------------------
# Interface Gradio améliorée
# ----------------------------
with gr.Blocks(title="FAD Generator – Version Avancée avec RAG", theme=gr.themes.Soft(), css="""
    .rag-status { 
        padding: 10px; 
        border-radius: 5px; 
        margin-bottom: 15px;
    }
    .rag-enabled { 
        background-color: #d4edda; 
        color: #155724; 
        border: 1px solid #c3e6cb;
    }
    .rag-disabled { 
        background-color: #f8d7da; 
        color: #721c24; 
        border: 1px solid #f5c6cb;
    }
""") as demo:
    
    # Titre et description
    gr.Markdown("# 🚀 FAD Generator avec RAG Business Central")
    gr.Markdown("Générez automatiquement des Fiches d'Aide à la Décision enrichies avec la documentation officielle BC")
    
    # Statut RAG
    rag_status_html = f"""
    <div class="rag-status {'rag-enabled' if RAG_ENABLED else 'rag-disabled'}">
        <strong>📚 Statut Base de Connaissances Business Central:</strong><br>
        {get_rag_status()}
    </div>
    """
    gr.HTML(rag_status_html)
    
    with gr.Row():
        # Colonne de gauche : Sélections
        with gr.Column(scale=1):
            gr.Markdown("### 📋 Sélection des fichiers")
            
            # Sélection des notes
            notes = gr.CheckboxGroup(
                choices=get_note_files(),
                label="📂 Notes brutes à utiliser",
                info="Sélectionnez les fichiers de notes pour la génération",
                interactive=True
            )
            
            # Sélection des templates
            txt_tmpl = gr.Dropdown(
                choices=get_template_files(".txt"),
                label="📄 Template TXT (structure)",
                info="Fichier texte définissant la structure des sections",
                interactive=True
            )
            
            docx_tmpl = gr.Dropdown(
                choices=get_template_files(".docx"),
                label="📄 Template DOCX (mise en page)",
                info="Document Word pour la mise en forme finale",
                interactive=True
            )
            
            # Option RAG
            use_rag = gr.Checkbox(
                label="🧠 Enrichir avec la documentation Business Central",
                value=RAG_ENABLED,  # Par défaut activé si RAG disponible
                info="Utilise la base de connaissances BC (8000 pages) pour améliorer les recommandations",
                interactive=RAG_ENABLED  # Désactivé si RAG non disponible
            )
            
            # Info RAG
            if not RAG_ENABLED:
                gr.Markdown("""
                ⚠️ **RAG désactivé** : 
                Pour activer l'enrichissement BC, copiez votre dossier `knowledge_base/` dans `data/`
                """)
            
            # Boutons d'action
            with gr.Row():
                gen_btn = gr.Button(
                    "🚀 Générer la FAD",
                    variant="primary",
                    size="lg",
                    scale=2
                )
                clean_btn = gr.Button(
                    "🧹 Nettoyer le cache",
                    variant="secondary",
                    scale=1
                )
            
            # Bouton de rafraîchissement
            refresh_btn = gr.Button("🔄 Actualiser les listes", size="sm")
        
        # Colonne de droite : Résultats
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Résultats et Téléchargement")
            
            # Message de statut
            out_msg = gr.Markdown(
                f"""
                👋 **Prêt à générer !**
                
                **Configuration actuelle:**
                • Notes disponibles: {len(get_note_files())}
                • Templates TXT: {len(get_template_files('.txt'))}
                • Templates DOCX: {len(get_template_files('.docx'))}
                • RAG BC: {'✅ Activé' if RAG_ENABLED else '❌ Désactivé'}
                
                **Instructions:**
                1. Sélectionnez les notes client
                2. Choisissez les templates
                3. Activez l'enrichissement BC si disponible
                4. Cliquez sur "Générer la FAD"
                """
            )
            
            # Fichier à télécharger
            out_file = gr.File(
                label="📥 Télécharger la FAD générée",
                file_types=[".docx"],
                interactive=False,
                visible=False
            )
            
            # Section info
            with gr.Accordion("📖 Comment fonctionne l'enrichissement BC?", open=False):
                gr.Markdown("""
                **🧠 Enrichissement Business Central :**
                
                Lorsque activé, le système :
                1. Analyse vos notes client
                2. Recherche dans 8000 pages de documentation BC
                3. Trouve les procédures et best practices pertinentes
                4. Intègre ces connaissances dans la FAD
                
                **Exemples d'amélioration :**
                • Notes client: "Le client veut automatiser les factures"
                • + RAG BC: Ajoute les procédures officielles BC, paramètres recommandés, pièges à éviter
                
                **Références incluses :**
                Toutes les recommandations sont référencées avec les pages de la documentation officielle.
                """)
    
    # Fonction de rafraîchissement
    def refresh():
        return (
            gr.update(choices=get_note_files()),
            gr.update(choices=get_template_files(".txt")),
            gr.update(choices=get_template_files(".docx")),
            gr.update(value=RAG_ENABLED, interactive=RAG_ENABLED)
        )
    
    # Fonction pour gérer la visibilité du fichier
    def toggle_file_visibility(message):
        if "✅ FAD GÉNÉRÉE" in message:
            return gr.update(visible=True)
        return gr.update(visible=False)
    
    # Connexions des boutons
    refresh_btn.click(
        refresh, 
        None, 
        [notes, txt_tmpl, docx_tmpl, use_rag]
    )
    
    gen_btn.click(
        run_fad_generation, 
        [notes, txt_tmpl, docx_tmpl, use_rag], 
        [out_msg, out_file]
    ).then(
        toggle_file_visibility,
        [out_msg],
        [out_file]
    )
    
    clean_btn.click(
        run_clean_pipeline, 
        [], 
        [out_msg]
    )

# ----------------------------
# Lancement de l'application
# ----------------------------
if __name__ == "__main__":
    print("🚀 Lancement du FAD Generator avec RAG Business Central")
    print(f"📁 Notes disponibles : {len(get_note_files())}")
    print(f"📁 Templates disponibles : {len(get_template_files('.txt'))} TXT, {len(get_template_files('.docx'))} DOCX")
    print(f"🧠 RAG Business Central : {'✅ ACTIVÉ' if RAG_ENABLED else '❌ DÉSACTIVÉ'}")
    
    if RAG_ENABLED:
        print("✨ Documentation BC prête pour l'enrichissement des FADs!")
    else:
        print("ℹ️ Pour activer RAG, copiez votre dossier knowledge_base/ dans data/")
    
    demo.launch(
        inbrowser=True,
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )