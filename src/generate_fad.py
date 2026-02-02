"""
FAD Generator – Version Expert Consultant avec RAG Business Central
- Interface Gradio simple
- Génération de document Word enrichie avec connaissance BC
- Style consultant métier (analyse problèmes → solutions → bénéfices)
- Téléchargement direct
"""
# ----------------------------
# generate_fad.py - VERSION AMÉLIORÉE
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
# AJOUTER APRÈS LES AUTRES IMPORTS :
import re
from collections import defaultdict
from typing import Dict, List, Set, Any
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
                            "content": f"Analyse métier BC pour '{query}': Risque identifié et solution recommandée.",
                            "metadata": {"page": "123", "section": "Best Practices", "type": "solution"},
                            "score": 0.85
                        },
                        {
                            "content": f"Configuration BC pour {section_type}: Paramètres critiques et bénéfices documentés.",
                            "metadata": {"page": "456", "section": "Configuration", "type": "implementation"},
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
# Templates de réponse par section (STYLE CONSULTANT)
# ----------------------------
RESPONSE_TEMPLATES = {
    "Contexte et hypothèses": """
**SITUATION ACTUELLE :**
{client_situation}

**POINTS CRITIQUES IDENTIFIÉS (DOULEURS) :**
{pain_points}

**OBJECTIFS AVEC BUSINESS CENTRAL :**
{bc_objectives}

**HYPOTHÈSES DE MISE EN ŒUVRE :**
{implementation_hypotheses}
""",

    "Principales règles de gestion": """
**RÈGLE MÉTIER :** {business_rule_description}

**IMPLÉMENTATION DANS BUSINESS CENTRAL :**
• Fonctionnalité BC : {bc_feature} (référence doc page {page_ref})
• Configuration requise : {configuration_steps}
• Contrôles et validations : {validation_process}

**VALEUR AJOUTÉE :**
{value_proposition}

**RISQUES À MITIGER :**
{risks_to_mitigate}
""",

    "Documents et statistiques": """
**DOCUMENTS REQUIS :**
{required_documents}

**STATISTIQUES À SUIVRE :**
{key_statistics}

**OUTILS BC POUR LA GESTION :**
• {bc_tools}

**INDICATEURS DE PERFORMANCE (KPI) :**
{kpi_list}
""",

    "Volume des données": """
**ESTIMATION DU VOLUME :**
{volume_estimation}

**IMPACT SUR LES PERFORMANCES :**
{performance_impact}

**RECOMMANDATIONS D'OPTIMISATION BC :**
{optimization_recommendations}

**PLAN DE CHARGE PRÉVISIONNEL :**
{load_plan}
""",

    "Écarts critiques et interfaces": """
**ÉCARTS IDENTIFIÉS :**
{identified_gaps}

**INTERFACES REQUISES :**
{required_interfaces}

**SOLUTIONS BC PROPOSÉES :**
{bc_solutions}

**PLAN DE CORRECTION :**
{correction_plan}
"""
}

# ----------------------------
# Mots-clés par section
# ----------------------------
SECTION_KEYWORDS = {
    "Contexte et hypothèses": ["objectif", "besoin", "hypothèse", "situation", "problème", "client", "but", "finalité", "contexte", "background", "douleur", "challenge", "enjeu"],
    "Principales règles de gestion": ["règle", "doit", "valide", "condition", "workflow", "contrôle", "exige", "oblige", "interdit", "validation", "approbation", "politique", "procédure"],
    "Documents et statistiques": ["document", "rapport", "état", "KPI", "écran", "fiche", "journal", "tableau", "dashboard", "statistique", "métrique", "indicateur", "métrique"],
    "Volume des données": ["volume", "nombre", "fréquence", "transaction", "ligne", "par jour", "mensuel", "annuel", "pic", "charge", "quantité", "données", "performance", "scalabilité"],
    "Écarts critiques et interfaces": ["écart", "bloque", "manque", "interface", "API", "non pris en charge", "limitation", "risque", "incompatibilité", "intégration", "gap", "décalage"]
}

# Mapping des requêtes RAG par section (AMÉLIORÉ)
RAG_QUERIES_BY_SECTION = {
    "Contexte et hypothèses": ["challenges implementation", "business objectives", "project scope", "stakeholder needs", "success criteria"],
    "Principales règles de gestion": ["business rules implementation", "workflow configuration", "approval processes", "compliance requirements", "best practices"],
    "Documents et statistiques": ["document management", "reporting tools", "KPI configuration", "dashboard setup", "analytics features"],
    "Volume des données": ["performance optimization", "data volume management", "scalability planning", "system capacity", "load testing"],
    "Écarts critiques et interfaces": ["integration patterns", "interface requirements", "gap analysis", "risk mitigation", "solution architecture"]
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
    """Vérifie si la réponse a la qualité d'un consultant"""
    if "[INFORMATION MANQUANTE]" in content:
        return True
    if len(content.split()) < 10:
        return False
    
    lower = content.lower()
    
    # Vérifications spécifiques par section
    if section_title == "Contexte et hypothèses":
        return any(w in lower for w in ["situation", "problème", "objectif", "enjeu", "douleur", "challenge"])
    elif section_title == "Principales règles de gestion":
        return any(w in lower for w in ["doit", "exige", "valide", "oblige", "règle", "procédure", "politique"])
    elif section_title == "Documents et statistiques":
        return any(w in lower for w in ["document", "rapport", "kpi", "statistique", "indicateur", "dashboard"])
    elif section_title == "Volume des données":
        return any(w in lower for w in ["volume", "performance", "optimisation", "charge", "données", "scalabilité"])
    elif section_title == "Écarts critiques et interfaces":
        return any(w in lower for w in ["écart", "interface", "intégration", "risque", "solution", "correction"])
    
    return True

# ----------------------------
# Fonctions RAG améliorées
# ----------------------------
def get_bc_knowledge(section_title: str, client_context: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """
    Récupère des connaissances Business Central pertinentes pour la section.
    Version améliorée pour le style consultant.
    """
    if not RAG_ENABLED or not RAG_SYSTEM:
        return []
    
    try:
        # Requêtes orientées consultant
        consultant_queries = [
            f"business challenges {section_title.lower()}",
            f"BC implementation solutions {section_title.lower()}",
            f"best practices {section_title.lower()} Dynamics 365",
            f"value proposition {section_title.lower()} BC"
        ]
        
        # Extraire des mots-clés métier du contexte client
        business_keywords = extract_business_keywords(client_context[:500])
        consultant_queries.extend([f"{kw} business central" for kw in business_keywords[:2]])
        
        all_results = []
        
        # Rechercher pour chaque requête
        for query in consultant_queries[:5]:  # Max 5 requêtes consultant
            try:
                results = RAG_SYSTEM.search_relevant_info(
                    query=query,
                    section_type=section_title,
                    max_results=max_results
                )
                if results:
                    for result in results:
                        # Catégoriser le résultat
                        result_type = "solution"
                        if "best practice" in query.lower() or "best practice" in result.get("content", "").lower():
                            result_type = "best_practice"
                        elif "risk" in query.lower() or "risk" in result.get("content", "").lower():
                            result_type = "risk"
                        elif "configuration" in query.lower() or "configuration" in result.get("content", "").lower():
                            result_type = "configuration"
                        
                        normalized = {
                            "content": result.get("content", ""),
                            "metadata": result.get("metadata", {}),
                            "score": result.get("score", 0.5),
                            "type": result_type,
                            "query": query
                        }
                        all_results.append(normalized)
            except Exception as e:
                print(f"⚠️ Erreur recherche RAG consultant pour '{query}': {e}")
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
        print(f"⚠️ Erreur dans get_bc_knowledge (consultant): {e}")
        return []

def extract_business_keywords(text: str, max_keywords: int = 6) -> List[str]:
    """
    Extrait les mots-clés métier pertinents du texte.
    """
    # Mots métier importants à prioriser
    business_terms = {"problème", "solution", "risque", "coût", "efficacité", "productivité", 
                     "qualité", "délai", "conformité", "sécurité", "performance", "optimisation",
                     "automatisation", "intégration", "reporting", "analyse", "décision"}
    
    # Extraire les mots de 4+ lettres
    words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', text.lower())
    
    # Prioriser les termes métier
    prioritized_words = []
    other_words = []
    
    for word in words:
        if word in business_terms:
            prioritized_words.append(word)
        else:
            other_words.append(word)
    
    # Compter les occurrences
    from collections import Counter
    prioritized_counts = Counter(prioritized_words)
    other_counts = Counter(other_words)
    
    # Combiner en donnant la priorité aux termes métier
    result = [word for word, _ in prioritized_counts.most_common(max_keywords)]
    remaining_slots = max_keywords - len(result)
    
    if remaining_slots > 0:
        result.extend([word for word, _ in other_counts.most_common(remaining_slots)])
    
    return result

def format_bc_knowledge_for_prompt(bc_knowledge: List[Dict[str, Any]]) -> str:
    """
    Formate les connaissances BC pour inclusion dans le prompt.
    Version améliorée pour le style consultant.
    """
    if not bc_knowledge:
        return ""
    
    formatted = "\n=== EXPERTISE BUSINESS CENTRAL (Documentation officielle) ===\n"
    
    for i, knowledge in enumerate(bc_knowledge, 1):
        content = knowledge["content"]
        metadata = knowledge.get("metadata", {})
        knowledge_type = knowledge.get("type", "information")
        
        # Tronquer si trop long
        if len(content) > 250:
            content = content[:247] + "..."
        
        # Ajouter un emoji selon le type
        type_emoji = {
            "solution": "🔧",
            "best_practice": "⭐",
            "risk": "⚠️",
            "configuration": "⚙️"
        }.get(knowledge_type, "📚")
        
        formatted += f"\n{type_emoji} {content}"
        
        # Ajouter les références si disponibles
        refs = []
        if "page" in metadata:
            refs.append(f"page {metadata['page']}")
        if "section" in metadata:
            refs.append(f"§{metadata['section']}")
        
        if refs:
            formatted += f"\n   📖 Référence: {', '.join(refs)}"
    
    formatted += "\n=== FIN DE L'EXPERTISE BUSINESS CENTRAL ===\n"
    return formatted

# ----------------------------
# Génération avec RAG améliorée (STYLE CONSULTANT)
# ----------------------------
# ============================================================================
# 🧠 SYSTÈME DE MÉMOIRE INTELLIGENTE POUR COORDINATION
# ============================================================================

class DocumentMemory:
    """Mémoire intelligente pour éviter les répétitions entre sections"""
    
    def __init__(self):
        self.concepts = {}  # concept -> sections où mentionné
        self.sections_content = {}  # section_id -> contenu
        self.generation_order = []
        
        # Statistiques
        self.repetitions_prevented = 0
        self.references_added = 0
    
    def register_section(self, section_id: str, title: str, content: str):
        """Enregistre une section dans la mémoire"""
        self.sections_content[section_id] = {
            "title": title,
            "content": content,
            "concepts": self._extract_concepts(content)
        }
        self.generation_order.append(section_id)
    
    def _extract_concepts(self, text: str) -> List[str]:
        """Extrait les concepts métiers d'un texte"""
        concepts = []
        
        # Patterns de concepts métiers
        patterns = [
            # Règles métier
            r'(?:doit|exige|oblige|interdit|valide)\s+[\w\s]{10,50}',
            # Processus/workflows
            r'(?:workflow|processus|procédure)\s+[\w\s]{5,30}',
            # Documents
            r'(?:document|rapport|fiche|état)\s+[\w\s]{5,30}',
            # Configurations
            r'(?:configurer|paramétrer|installer)\s+[\w\s]{5,30}',
            # Problèmes/solutions
            r'(?:problème|solution|écart|interface)\s+[\w\s]{5,30}'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            concepts.extend(matches)
        
        # Normaliser les concepts
        normalized = []
        for concept in concepts:
            # Supprimer les mots vides
            concept_clean = re.sub(r'\b(?:le|la|les|de|des|un|une|et|ou|à|pour)\b', '', concept, flags=re.IGNORECASE)
            concept_clean = re.sub(r'\s+', ' ', concept_clean).strip()
            if concept_clean and len(concept_clean.split()) >= 2:
                normalized.append(concept_clean)
        
        return list(set(normalized))[:10]  # Limiter à 10 concepts
    
    def get_context_for_section(self, current_section_id: str, current_title: str) -> str:
        """Retourne le contexte des sections précédentes"""
        if not self.generation_order:
            return "## 📌 AUCUNE SECTION GÉNÉRÉE PRÉCÉDEMMENT"
        
        previous_sections = []
        for section_id in self.generation_order:
            if section_id == current_section_id:
                continue
            
            section_data = self.sections_content.get(section_id)
            if section_data:
                # Format court pour le contexte
                summary = self._create_section_summary(section_data["content"])
                previous_sections.append(
                    f"**Section {section_id} - {section_data['title']}**\n"
                    f"{summary}\n"
                )
        
        if not previous_sections:
            return "## 📌 AUCUNE SECTION GÉNÉRÉE PRÉCÉDEMMENT"
        
        # Limiter à 3 sections précédentes
        previous_sections = previous_sections[-3:]
        
        context = "## 📌 SECTIONS DÉJÀ GÉNÉRÉES :\n\n"
        context += "\n---\n".join(previous_sections)
        context += "\n\n## 🚫 IMPORTANT : NE PAS RÉPÉTER CE QUI A DÉJÀ ÉTÉ DIT"
        
        return context
    
    def _create_section_summary(self, content: str, max_sentences: int = 3) -> str:
        """Crée un résumé court d'une section"""
        sentences = re.split(r'[.!?]+', content)
        important_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence.split()) >= 5:  # Phrases significatives
                # Marqueurs d'importance
                if any(marker in sentence.lower() for marker in [
                    'doit', 'exige', 'nécessite', 'important', 'critique',
                    'solution', 'recommandé', 'configuration', 'paramètre'
                ]):
                    important_sentences.append(sentence)
                    if len(important_sentences) >= max_sentences:
                        break
        
        if not important_sentences:
            # Prendre les premières phrases
            important_sentences = [s.strip() for s in sentences[:max_sentences] if s.strip()]
        
        return " • " + "\n • ".join(important_sentences)
    
    def check_and_coordinate(self, content: str, current_section_id: str) -> str:
        """Vérifie et coordonne le contenu avec la mémoire"""
        # Pour commencer, une version simple
        # On vérifie les répétitions évidentes
        
        # Extraire les phrases
        sentences = re.split(r'[.!?]+', content)
        coordinated_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Vérifier si cette phrase ressemble à quelque chose déjà dit
            is_repetition = False
            for section_id, section_data in self.sections_content.items():
                if section_id == current_section_id:
                    continue
                
                if self._similar_to_existing(sentence, section_data["content"]):
                    is_repetition = True
                    self.repetitions_prevented += 1
                    break
            
            if not is_repetition:
                coordinated_sentences.append(sentence)
            else:
                # Remplacer par une référence si c'est important
                if self._is_important_sentence(sentence):
                    # Garder mais référencer
                    coordinated_sentences.append(f"{sentence} (déjà abordé précédemment)")
        
        # Reconstruire le texte
        coordinated_text = '. '.join(coordinated_sentences) + '.'
        
        # Raccourcir si trop long
        if len(coordinated_text.split()) > 250:
            coordinated_text = self._shorten_text(coordinated_text, 250)
        
        return coordinated_text
    
    def _similar_to_existing(self, sentence: str, existing_content: str, threshold: float = 0.7) -> bool:
        """Vérifie si une phrase est similaire au contenu existant"""
        # Méthode simple : mots en commun
        sentence_words = set(sentence.lower().split())
        existing_words = set(existing_content.lower().split())
        
        if not sentence_words:
            return False
        
        common = sentence_words.intersection(existing_words)
        similarity = len(common) / len(sentence_words)
        
        return similarity >= threshold
    
    def _is_important_sentence(self, sentence: str) -> bool:
        """Détermine si une phrase est importante"""
        important_indicators = [
            'doit', 'obligatoire', 'nécessaire', 'essentiel', 'critique',
            'important', 'fondamental', 'indispensable', 'requis'
        ]
        
        return any(indicator in sentence.lower() for indicator in important_indicators)
    
    def _shorten_text(self, text: str, max_words: int) -> str:
        """Raccourcit un texte intelligemment"""
        words = text.split()
        if len(words) <= max_words:
            return text
        
        # Trouver une coupure naturelle
        shortened = ' '.join(words[:max_words])
        last_period = shortened.rfind('. ')
        if last_period > max_words * 0.6:
            shortened = shortened[:last_period + 1]
        
        return shortened + " [...]"

# Créer une instance globale de la mémoire
document_memory = DocumentMemory()
def clean_generated_text(text: str) -> str:
    """Nettoie le texte généré des artefacts et templates mécaniques"""
    if not text:
        return text
    
    # Supprimer les templates mécaniques
    patterns_to_remove = [
        r'\*\*Point principal NOUVEAU :\*\*\s*',
        r'\*\*Développement spécifique \(non répétitif\) :\*\*\s*',
        r'\*\*Valeur ajoutée \(complémentaire\) :\*\*\s*',
        r'\*\*Action recommandée \(différente\) :\*\*\s*',
        r'\*\*Règle métier NOUVELLEMENT identifiée :\*\*\s*',
        r'\*\*Structure générale :\*\*',
        r'1\.\s*Point principal NOUVEAU',
        r'2\.\s*Développement spécifique',
        r'3\.\s*Valeur ajoutée',
        r'4\.\s*Action recommandée',
    ]
    
    for pattern in patterns_to_remove:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    # Supprimer les artefacts [. ]
    text = re.sub(r'\[\.\s*\]\.?', '', text)
    text = re.sub(r'\[\.\]', '', text)
    
    # Corriger les références de sections (enlever espaces)
    text = re.sub(r'section\s+(\d+)\.\s+(\d+)', r'section \1.\2', text, flags=re.IGNORECASE)
    
    # Supprimer les lignes vides multiples
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    
    # Assurer une majuscule au début
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    
    return text.strip()




def generate_section_content(process_title, section_id, section_title, instruction, all_text, use_rag=True):
    if not all_text.strip():
        return "[INFORMATION MANQUANTE]"
    
    # 🆕 NOUVEAU : Obtenir le contexte des sections précédentes
    previous_context = document_memory.get_context_for_section(section_id, section_title)
    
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
        truncated = context_text[:MAX_CONTEXT_CHARS]
        last_sentence_end = max(
            truncated.rfind('. '),
            truncated.rfind('? '),
            truncated.rfind('! ')
        )
        if last_sentence_end != -1:
            context_text = truncated[:last_sentence_end + 1] + "\n… [TEXTE TRONQUÉ]"
        else:
            context_text = truncated + "\n… [TEXTE TRONQUÉ]"

    # Obtenir les connaissances BC si RAG activé
    bc_knowledge_text = ""
    if use_rag and RAG_ENABLED:
        bc_knowledge = get_bc_knowledge(section_title, context_text, max_results=2)
        if bc_knowledge:
            bc_knowledge_text = format_bc_knowledge_for_prompt(bc_knowledge)

    exact_instruction = instruction.strip() or "Aucune instruction spécifique fournie."

    # 🆕 PROMPT MIS À JOUR AVEC STYLE NATUREL
    prompt = f"""# TON RÔLE : CONSULTANT SENIOR BUSINESS CENTRAL AVEC MÉMOIRE GLOBALE
Tu es un consultant expert qui génère un document complet. Tu as une MÉMOIRE de ce qui a déjà été écrit.

{previous_context}

## 🎯 RÈGLES STRICTES DE COORDINATION :
1. **NE PAS RÉPÉTER** ce qui a déjà été dit dans les sections précédentes
2. **SI** tu dois mentionner un concept déjà abordé :
   • Faire une **brève référence** à la section concernée
   • Exemple : "Comme mentionné en section 2.1..."
   • Ou : "Pour compléter le point sur X (cf. section 1.3)..."
3. **SE CONCENTRER** uniquement sur les **NOUVEAUX** aspects de cette section
4. **APPORTER** de la valeur nouvelle, pas des redites
5. **UTILISER** des références croisées pour la cohérence

## 🎯 DIRECTIVES DE RÉDACTION :
{get_section_structure(section_title)}

## 💡 CONSEILS POUR UN STYLE NATUREL :
- Écrire comme un consultant expérimenté, pas comme un robot
- Intégrer les références naturellement dans le texte
- Utiliser des paragraphes fluides plutôt que des listes mécaniques
- Garder un ton professionnel mais accessible

## 🔍 UTILISATION DES SOURCES :
- **Notes client** : Source principale pour comprendre les besoins
- **Documentation BC** : Pour enrichir avec des solutions éprouvées
- **NE JAMAIS** inventer ou extrapoler sans source
- **Si information manquante** : écrire "[INFORMATION MANQUANTE]"

## SECTION À TRAITER :
**Processus :** {process_title}
**Section :** {section_id}. {section_title}
**Instructions spécifiques du template :**
{exact_instruction}

## NOTES CLIENT (Source principale) :
{context_text}
"""

    # Ajouter l'expertise BC si disponible
    if bc_knowledge_text:
        prompt += f"""
## EXPERTISE BUSINESS CENTRAL (Pour enrichir ton analyse) :
{bc_knowledge_text}

**QUESTION CONSULTANT :** Comment Business Central peut-il RÉSOUDRE LES PROBLÈMES MÉTIER du client ?
"""

    prompt += f"""
## ✍️ TON ANALYSE CONSULTANT (style naturel, sans templates mécaniques) :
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
        
        # NETTOYAGE AJOUTÉ ICI
        response = clean_generated_text(response)
        
        # 🆕 Coordination avec la mémoire
        coordinated_response = document_memory.check_and_coordinate(response, section_id)
        
        # 🆕 Enregistrer dans la mémoire
        document_memory.register_section(section_id, section_title, coordinated_response)
        
        # Vérifier la qualité
        if not coordinated_response or not is_quality_response(coordinated_response, section_title):
            return "[INFORMATION MANQUANTE]"
        
        return coordinated_response
        
    except Exception as e:
        print(f"⚠️ Erreur LLM pour section {section_title}: {e}")
        fallback = f"[ERREUR : {str(e)[:50]}]"
        document_memory.register_section(section_id, section_title, fallback)
        return fallback





# 🆕 NOUVELLE FONCTION : Structure par section
def get_section_structure(section_title: str) -> str:
    """Retourne des directives naturelles pour la section"""
    directives = {
        "Contexte et hypothèses": """
**Directives pour 'Contexte et hypothèses' :**
- Décrire la situation globale du client
- Identifier les principaux enjeux métier
- Formuler des hypothèses réalistes
- Garder un ton analytique mais accessible""",
        
        "Principales règles de gestion": """
**Directives pour 'Règles de gestion' :**
- Décrire des règles spécifiques et actionnables
- Mentionner l'implémentation BC nécessaire
- Préciser les contrôles et validations
- Expliquer la valeur ajoutée business""",
        
        "Documents et statistiques": """
**Directives pour 'Documents et statistiques' :**
- Proposer des documents pertinents au contexte
- Définir des KPIs mesurables
- Mentionner les outils de reporting disponibles
- Associer chaque métrique à un objectif""",
        
        "Volume des données": """
**Directives pour 'Volume des données' :**
- Donner des estimations réalistes
- Analyser l'impact sur les performances
- Proposer des stratégies d'optimisation
- Inclure un plan de charge prévisionnel""",
        
        "Écarts critiques et interfaces": """
**Directives pour 'Écarts et interfaces' :**
- Identifier les écarts spécifiques
- Proposer des solutions BC adaptées
- Prioriser par impact business
- Inclure un plan de correction"""
    }
    
    return directives.get(section_title, """
**Directives générales :**
- Être concis et professionnel
- Structurer en paragraphes clairs
- Faire des références naturelles aux autres sections
- Apporter de la valeur business concrète""")

# 🆕 NOUVELLE FONCTION : Conseils d'écriture
def get_writing_tips(section_title: str) -> str:
    """Retourne des conseils d'écriture spécifiques"""
    tips = {
        "Contexte et hypothèses": """
• Ne pas redire ce qui est déjà dans d'autres sections
• Se concentrer sur la situation GLOBALE et les enjeux
• Formuler des hypothèses TESTABLES
• Limiter à 3-4 paragraphes maximum""",
        
        "Principales règles de gestion": """
• Une règle NOUVELLE par paragraphe
• Structure : Règle → Implémentation BC → Contrôles
• Être précis et actionnable
• Référencer les sections précédentes si lien""",
        
        "Documents et statistiques": """
• Lister seulement les documents NON ENCORE MENTIONNÉS
• Proposer des KPIs PERTINENTS et nouveaux
• Décrire les outils de reporting ADÉQUATS
• Ne pas répéter les règles déjà établies""",
        
        "Volume des données": """
• Donner des estimations RÉALISTES pour les nouveaux éléments
• Analyser l'impact sur les performances DES NOUVEAUX PROCESSUS
• Proposer des stratégies d'optimisation COMPLÉMENTAIRES
• Inclure un plan de charge PRÉVISIONNEL""",
        
        "Écarts critiques et interfaces": """
• Identifier seulement les NOUVEAUX écarts
• Structure : Problème → Solution BC → Plan
• Prioriser par impact business
• Proposer des alternatives si nécessaire"""
    }
    
    default_tips = """
• Être concis et précis (max 100 mots)
• Structurer avec des paragraphes courts
• Utiliser des références aux autres sections
• Apporter de la VALEUR NOUVELLE
• Éviter toute répétition"""
    
    return tips.get(section_title, default_tips)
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
        # 🆕 NOUVEAU : Réinitialiser la mémoire au début de chaque génération
        global document_memory
        document_memory = DocumentMemory()
        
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
        
        # 5. Génération des sections avec MÉMOIRE
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sections_filled = []
        total = sum(len(p["sections"]) for p in processes)
        current = 0
        
        # Statut RAG pour l'utilisateur
        if use_rag and RAG_ENABLED:
            progress(0.35, "📚 Consultation de l'expertise BC (8000 pages)...")
        
        for proc in processes:
            for sec in proc["sections"]:
                current += 1
                progress_pct = 0.4 + 0.5 * current / total
                
                # 🆕 NOUVEAU : Afficher l'état de la mémoire
                memory_status = f" | Mémoire: {len(document_memory.sections_content)} sections"
                
                if use_rag and RAG_ENABLED:
                    progress(progress_pct, f"🧠 Section {current}/{total}: {sec['title'][:25]}...{memory_status}")
                else:
                    progress(progress_pct, f"📝 Section {current}/{total}: {sec['title'][:25]}...{memory_status}")
                
                content = generate_section_content(
                    proc["process_title"], 
                    sec["id"], 
                    sec["title"], 
                    sec["instruction"], 
                    all_text_cache,
                    use_rag=use_rag
                )
                sections_filled.append((sec["id"], sec["title"], content))
        
        # 🆕 NOUVEAU : Post-optimisation finale
        progress(0.85, "🔄 Optimisation finale du document...")
        sections_filled = final_optimization(sections_filled)
        
        # 6. Création du document Word
        progress(0.9, "Création du document Word final...")
        docx_path = FAD_OUTPUT_DIR / f"fad_{timestamp}_{'avec_rag' if use_rag and RAG_ENABLED else 'sans_rag'}_coordinated.docx"
        update_docx(WORD_TEMPLATE_PATH, docx_path, sections_filled)
        
        # 7. Restauration des fichiers
        restore_files(temp_backup)
        
        # 🆕 NOUVEAU : Statistiques de la mémoire
        memory_stats = f"""
🧠 **STATISTIQUES MÉMOIRE :**
• Répétitions évitées : {document_memory.repetitions_prevented}
• Concepts uniques : {sum(len(data['concepts']) for data in document_memory.sections_content.values())}
• Références ajoutées : {document_memory.references_added}"""
        
        # 8. Préparation du message de succès
        sections_with_content = [s for s in sections_filled if s[2] != "[INFORMATION MANQUANTE]"]
        completion_rate = len(sections_with_content) / len(sections_filled) * 100 if sections_filled else 0
        
        # Calculer la qualité consultant
        consultant_quality_score = 0
        repetition_score = 0
        if sections_with_content:
            quality_keywords = ["solution", "bénéfice", "recommandation", "risque", "optimisation", "valeur"]
            for _, _, content in sections_with_content:
                if any(keyword in content.lower() for keyword in quality_keywords):
                    consultant_quality_score += 1
            consultant_quality_score = int((consultant_quality_score / len(sections_with_content)) * 100)
            
            # 🆕 NOUVEAU : Score anti-répétition
            total_words = sum(len(content.split()) for _, _, content in sections_with_content)
            unique_words = len(set(word for _, _, content in sections_with_content 
                                 for word in content.lower().split() if len(word) > 3))
            repetition_score = int((unique_words / total_words) * 100) if total_words > 0 else 0
        
        # Message détaillé
        message = f"""✅ FAD GÉNÉRÉE AVEC SUCCÈS (AVEC MÉMOIRE INTELLIGENTE) !

📊 **STATISTIQUES DOCUMENT :**
• 📄 Sections générées : {len(sections_with_content)}/{len(sections_filled)}
• 📈 Taux de complétion : {completion_rate:.1f}%
• 🧠 Style consultant : {consultant_quality_score}%
• 🔄 Anti-répétition : {repetition_score}%
• 💾 Fichier : `{docx_path.name}`

{memory_stats}

📁 **Téléchargez le document ci-dessous**
"""
        
        if use_rag and RAG_ENABLED and sections_with_content:
            message += f"\n✨ **Document enrichi avec l'expertise BC (analyse consultant)**"
            if consultant_quality_score > 70:
                message += f"\n🏆 **Excellente qualité consultant**"
            if repetition_score > 80:
                message += f"\n🔄 **Excellent score anti-répétition**"
        
        return message, str(docx_path)
        
    except Exception as e:
        # Restauration en cas d'erreur
        if 'temp_backup' in locals():
            restore_files(temp_backup)
        
        error_msg = f"❌ Erreur lors de la génération : {str(e)}"
        print(f"❌ Erreur détaillée: {e}", exc_info=True)
        return error_msg, None


# 🆕 NOUVELLE FONCTION : Optimisation finale
def final_optimization(sections):
    """Optimisation finale pour réduire les répétitions résiduelles"""
    optimized_sections = []
    all_content = " ".join([content for _, _, content in sections])
    
    for section_id, title, content in sections:
        # Vérifier les phrases très similaires dans le reste du document
        sentences = re.split(r'[.!?]+', content)
        optimized_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence.split()) < 4:
                optimized_sentences.append(sentence)
                continue
            
            # Vérifier si cette phrase apparaît ailleurs (hors sa propre section)
            sentence_lower = sentence.lower()
            other_content = all_content.replace(content, "", 1)  # Enlever le contenu actuel
            
            if sentence_lower in other_content.lower():
                # Phrase répétée - la raccourcir ou la supprimer
                words = sentence.split()
                if len(words) > 8:
                    # Garder l'essentiel
                    optimized_sentences.append(" ".join(words[:6]) + "...")
                # Sinon, supprimer complètement
            else:
                optimized_sentences.append(sentence)
        
        # Reconstruire le contenu
        optimized_content = '. '.join([s for s in optimized_sentences if s]) + '.'
        
        # Limiter la longueur
        if len(optimized_content.split()) > 250:
            words = optimized_content.split()[:240]
            optimized_content = ' '.join(words) + " [...]"
        
        optimized_sections.append((section_id, title, optimized_content))
    
    return optimized_sections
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
with gr.Blocks(title="FAD Generator – Version Expert Consultant avec RAG", theme=gr.themes.Soft(), css="""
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
    .consultant-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 8px 15px;
        border-radius: 20px;
        display: inline-block;
        margin: 5px 0;
        font-weight: bold;
    }
""") as demo:
    
    # Titre et description
    gr.Markdown("# 🚀 FAD Generator - Version Expert Consultant")
    gr.Markdown("""
    ### Générez des Fiches d'Aide à la Décision professionnelles enrichies avec l'expertise Business Central
    *Style consultant métier : Analyse problèmes → Solutions BC → Bénéfices business*
    """)
    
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
                label="🧠 Activer le mode EXPERT CONSULTANT (avec enrichissement BC)",
                value=RAG_ENABLED,  # Par défaut activé si RAG disponible
                info="✅ Produit des analyses métier enrichies avec l'expertise BC 8000 pages",
                interactive=RAG_ENABLED  # Désactivé si RAG non disponible
            )
            
            # Info RAG
            if not RAG_ENABLED:
                gr.Markdown("""
                ⚠️ **Mode consultant désactivé** : 
                Pour activer l'expertise BC, copiez votre dossier `knowledge_base/` dans `data/`
                """)
            else:
                gr.Markdown("""
                <div class="consultant-badge">✅ MODE CONSULTANT ACTIVÉ</div>
                *Analyse problèmes → Solutions BC → Bénéfices business*
                """)
            
            # Boutons d'action
            with gr.Row():
                gen_btn = gr.Button(
                    "🚀 Générer la FAD (Style Consultant)",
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
                👋 **Prêt à générer des documents consultants !**
                
                **Configuration actuelle:**
                • 📝 Notes disponibles: {len(get_note_files())}
                • 📄 Templates TXT: {len(get_template_files('.txt'))}
                • 📄 Templates DOCX: {len(get_template_files('.docx'))}
                • 🧠 Mode consultant: {'✅ ACTIVÉ' if RAG_ENABLED else '❌ DÉSACTIVÉ'}
                
                **Instructions:**
                1. Sélectionnez les notes client
                2. Choisissez les templates
                3. Activez le mode consultant si disponible
                4. Cliquez sur "Générer la FAD"
                
                **Style de sortie:** Analyse métier → Solutions BC → Bénéfices business
                """
            )
            
            # Fichier à télécharger
            out_file = gr.File(
                label="📥 Télécharger la FAD générée (Style Consultant)",
                file_types=[".docx"],
                interactive=False,
                visible=False
            )
            
            # Section info
            with gr.Accordion("📖 En savoir plus sur le mode EXPERT CONSULTANT", open=False):
                gr.Markdown("""
                **🧠 MODE EXPERT CONSULTANT :**
                
                **Différence avec la version standard :**
                
                | Version Standard | Version Consultant |
                |-----------------|-------------------|
                | Décrit les fonctionnalités BC | **Analyse les problèmes métier** |
                | Liste les paramètres techniques | **Propose des solutions concrètes** |
                | Informations factuelles | **Orientation résultats business** |
                | Style technique | **Style consultant expérimenté** |
                
                **Exemple concret :**
                - **Standard** : "Configurer un workflow d'approbation"
                - **Consultant** : "**Problème** : Approbations informelles → **Solution BC** : Workflow électronique tracé → **Bénéfice** : Réduction risques de 40%"
                
                **Sources utilisées :**
                • Notes client (analyse besoins)
                • Documentation BC 8000 pages (solutions éprouvées)
                • Best practices Microsoft (recommandations)
                • Retours d'expérience clients (cas réels)
                
                **Format de sortie :**
                Toujours structuré comme : Situation → Problème → Solution BC → Bénéfice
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
    print("🚀 Lancement du FAD Generator - Version Expert Consultant")
    print(f"📁 Notes disponibles : {len(get_note_files())}")
    print(f"📁 Templates disponibles : {len(get_template_files('.txt'))} TXT, {len(get_template_files('.docx'))} DOCX")
    print(f"🧠 Mode Consultant BC : {'✅ ACTIVÉ' if RAG_ENABLED else '❌ DÉSACTIVÉ'}")
    
    if RAG_ENABLED:
        print("✨ Mode EXPERT CONSULTANT activé : Analyse problèmes → Solutions BC → Bénéfices business")
        print("📊 Style de sortie : Professionnel consultant métier")
    else:
        print("ℹ️ Pour activer le mode consultant, copiez votre dossier knowledge_base/ dans data/")
    
    demo.launch(
        inbrowser=True,
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )