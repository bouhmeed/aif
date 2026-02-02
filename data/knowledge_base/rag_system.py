"""
Système RAG intelligent pour Dynamics 365 Business Central
Comprend l'intention des questions et enrichit les requêtes pour une meilleure recherche
Version adaptée pour le FAD Generator
"""

import os
import json
import pickle
import logging
import re
from dotenv import load_dotenv
import yaml
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Import FAISS
try:
    import faiss
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False

# Import Groq
try:
    from groq import Groq
    HAVE_GROQ = True
except ImportError:
    HAVE_GROQ = False
    print("Groq non installé. Installation: pip install groq")

logger = logging.getLogger(__name__)

# ============================================================================
# MODULE D'ENRICHISSEMENT DE REQUÊTE
# ============================================================================

class QueryEnhancer:
    """Améliore et enrichit les requêtes utilisateur pour une meilleure recherche"""
    
    # Synonymes et termes associés pour Business Central
    BUSINESS_CENTRAL_SYNONYMS = {
        "facture": ["invoice", "billing", "facturation", "note", "note de crédit", "facture client", "facture vente"],
        "client": ["customer", "buyer", "acheteur", "consommateur", "partenaire"],
        "fournisseur": ["vendor", "supplier", "vendeur", "prestataire", "partenaire fournisseur"],
        "commande": ["order", "purchase order", "sales order", "bon de commande", "commande client", "commande vente"],
        "devis": ["quote", "quotation", "estimation", "proposal", "offre", "devis client"],
        "stock": ["inventory", "warehouse", "entrepôt", "marchandise", "articles", "produits"],
        "paiement": ["payment", "settlement", "remittance", "versement", "règlement"],
        "comptabilité": ["accounting", "finance", "bookkeeping", "gestion financière", "compta"],
        "rapport": ["report", "statement", "analysis", "dashboard", "tableau de bord", "état"],
        "configuration": ["setup", "installation", "paramétrage", "customization", "configuration initiale"],
        "utilisateur": ["user", "operator", "agent", "employé", "collaborateur"],
        "société": ["company", "business", "enterprise", "firme", "organisation", "entité"],
        "produit": ["product", "item", "article", "service", "bien"],
        "tva": ["vat", "tax", "taxe", "taxation", "value added tax"],
        "banque": ["bank", "banking", "compte bancaire", "financial institution"],
        "budget": ["budgeting", "forecast", "prévision", "planification budgétaire"],
        "projet": ["project", "job", "tâche", "mission", "chantier"],
        "production": ["manufacturing", "fabrication", "assembly", "assemblage"],
        "rh": ["ressources humaines", "human resources", "hr", "personnel", "employés"],
    }
    
    # Intentions communes et leurs patterns
    QUESTION_INTENTS = {
        "how_to": ["comment", "comment faire", "procédure", "étapes", "guide", "tutoriel", 
                   "marche à suivre", "comment procéder", "comment créer", "comment configurer"],
        "what_is": ["qu'est-ce que", "c'est quoi", "définition", "signifie", "explique",
                    "que veut dire", "définir", "explication de"],
        "configuration": ["configurer", "paramétrer", "installer", "mettre en place", "setup",
                          "initialiser", "déployer", "implémenter"],
        "troubleshooting": ["erreur", "problème", "ne fonctionne pas", "bug", "dépanner",
                            "solution", "résoudre", "corriger", "fix", "panne"],
        "comparison": ["différence", "comparer", "vs", "contre", "quel est le meilleur",
                       "avantages inconvénients", "comparaison entre"],
        "best_practice": ["meilleure pratique", "conseil", "recommandation", "astuce",
                          "bonnes pratiques", "tips", "recommandé"],
        "reporting": ["rapport", "générer un rapport", "exporter", "statistiques",
                      "analyse", "tableau de bord", "kpi"],
        "migration": ["migrer", "importer", "exporter", "transférer", "convertir",
                      "passer de", "migration depuis"],
    }
    
    # Mots vides en français
    FRENCH_STOP_WORDS = {
        'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 'ou', 'à', 'au', 'aux',
        'dans', 'sur', 'pour', 'par', 'avec', 'sans', 'sous', 'chez', 'est', 'sont', 'a',
        'comment', 'quoi', 'quel', 'quelle', 'quels', 'quelles', 'pourquoi', 'quand',
        'où', 'qui', 'que', 'dont', 'mon', 'ton', 'son', 'notre', 'votre', 'leur',
        'ce', 'cet', 'cette', 'ces', 'je', 'tu', 'il', 'elle', 'nous', 'vous', 'ils',
        'elles', 'me', 'te', 'se', 'nous', 'vous', 'y', 'en', 'ne', 'pas', 'plus',
        'très', 'trop', 'aussi', 'bien', 'mal', 'peu', 'beaucoup', 'tout', 'tous'
    }
    
    # Domaines métier et leurs mots-clés
    BUSINESS_AREAS = {
        'finance': ['facture', 'comptabilité', 'paiement', 'budget', 'taxe', 'tva', 
                    'banque', 'compte', 'écriture', 'balance', 'trésorerie'],
        'sales': ['client', 'devis', 'commande', 'vente', 'commercial', 'chiffre',
                  'offre', 'proposition', 'négociation', 'suivi'],
        'purchasing': ['fournisseur', 'achat', 'commande fournisseur', 'bon commande',
                       'appel d\'offres', 'sourcing', 'approvisionnement'],
        'inventory': ['stock', 'inventaire', 'entrepôt', 'article', 'marchandise',
                      'réception', 'expédition', 'niveau de stock'],
        'manufacturing': ['production', 'nomenclature', 'gammes', 'assemblage',
                          'ordre de fabrication', 'planification', 'capacité'],
        'administration': ['utilisateur', 'configuration', 'sécurité', 'profil', 'paramètre',
                           'permission', 'rôle', 'droit d\'accès'],
        'project': ['projet', 'job', 'tâche', 'mission', 'chantier', 'ressource',
                    'planification', 'suivi', 'coût'],
        'human_resources': ['employé', 'rh', 'paie', 'congé', 'absence', 'contrat',
                            'compétence', 'formation', 'recrutement'],
        'reporting': ['rapport', 'analyse', 'tableau de bord', 'kpi', 'statistique',
                      'export', 'indicateur', 'métrique'],
    }
    
    @staticmethod
    def enhance_query(original_query: str) -> Dict[str, Any]:
        """
        Enrichit une requête utilisateur pour améliorer la recherche
        
        Returns:
            Dict avec requête originale, enrichie, intentions et termes clés
        """
        query_lower = original_query.lower().strip()
        
        # 1. Détecter l'intention
        detected_intents = QueryEnhancer._detect_intents(query_lower)
        
        # 2. Extraire les termes clés
        keywords = QueryEnhancer._extract_keywords(query_lower)
        
        # 3. Normaliser la requête
        normalized = QueryEnhancer._normalize_query(query_lower)
        
        # 4. Détecter le domaine métier
        business_area = QueryEnhancer._detect_business_area(query_lower, keywords)
        
        # 5. Générer des variantes de recherche
        search_variants = QueryEnhancer._generate_search_variants(
            original_query, detected_intents, keywords, business_area
        )
        
        # 6. Construire la requête enrichie
        enhanced_query = QueryEnhancer._build_enhanced_query(
            normalized, detected_intents, keywords, business_area
        )
        
        return {
            "original_query": original_query,
            "normalized_query": normalized,
            "detected_intents": detected_intents,
            "keywords": keywords,
            "business_area": business_area,
            "search_variants": search_variants,
            "enhanced_query": enhanced_query,
            "query_type": QueryEnhancer._determine_query_type(detected_intents, business_area)
        }
    
    @staticmethod
    def _detect_intents(query: str) -> List[str]:
        """Détecte les intentions dans la requête"""
        intents = []
        for intent, patterns in QueryEnhancer.QUESTION_INTENTS.items():
            for pattern in patterns:
                if pattern in query:
                    intents.append(intent)
                    break
        return list(set(intents))
    
    @staticmethod
    def _extract_keywords(query: str) -> List[str]:
        """Extrait les mots-clés de la requête"""
        keywords = []
        
        # Chercher les termes spécifiques à Business Central
        for term, synonyms in QueryEnhancer.BUSINESS_CENTRAL_SYNONYMS.items():
            if term in query:
                keywords.append(term)
                # Ajouter les 3 premiers synonymes
                keywords.extend(synonyms[:3])
        
        # Extraire les mots significatifs (non stop words, > 2 caractères)
        words = query.split()
        for word in words:
            word_clean = re.sub(r'[^\w]', '', word.lower())
            if (len(word_clean) > 2 and 
                word_clean not in QueryEnhancer.FRENCH_STOP_WORDS and
                word_clean not in keywords):
                keywords.append(word_clean)
        
        return list(set(keywords))[:15]  # Limiter à 15 mots-clés
    
    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalise la requête pour la recherche"""
        # Supprimer la ponctuation
        query = re.sub(r'[^\w\s]', ' ', query)
        
        # Supprimer les mots vides
        words = [word for word in query.split() 
                if word.lower() not in QueryEnhancer.FRENCH_STOP_WORDS]
        
        # Lemmatisation basique (supprimer les pluriels simples)
        normalized_words = []
        for word in words:
            if word.endswith('s') and len(word) > 3:
                normalized_words.append(word[:-1])  # Retirer le 's' final
            elif word.endswith('x') and len(word) > 3:
                normalized_words.append(word[:-1])  # Retirer le 'x' final
            else:
                normalized_words.append(word)
        
        return ' '.join(normalized_words)
    
    @staticmethod
    def _detect_business_area(query: str, keywords: List[str]) -> str:
        """Détecte le domaine métier de la requête"""
        query_lower = query.lower()
        scores = {}
        
        for area, area_keywords in QueryEnhancer.BUSINESS_AREAS.items():
            score = 0
            for kw in area_keywords:
                if kw in query_lower:
                    score += 2  # Bonus si dans la requête directe
                # Vérifier aussi dans les mots-clés extraits
                if any(kw in k for k in keywords):
                    score += 1
            
            if score > 0:
                scores[area] = score
        
        # Retourner le domaine avec le score le plus élevé
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        
        return 'general'
    
    @staticmethod
    def _generate_search_variants(original_query: str, intents: List[str], 
                                 keywords: List[str], business_area: str) -> List[str]:
        """Génère des variantes de recherche"""
        variants = [original_query]
        query_lower = original_query.lower()
        
        # 1. Variante sans les mots de question
        question_words = ['comment', 'quoi', 'quel', 'quelle', 'pourquoi', 
                         'comment faire', 'qu\'est-ce que', 'c\'est quoi']
        clean_query = query_lower
        for qw in question_words:
            clean_query = clean_query.replace(qw, '')
        if clean_query.strip():
            variants.append(clean_query.strip())
        
        # 2. Variante avec termes techniques anglais
        technical_variant = query_lower
        tech_mapping = {
            'facture': 'invoice',
            'client': 'customer', 
            'fournisseur': 'vendor',
            'devis': 'quote',
            'commande': 'order',
            'stock': 'inventory'
        }
        for fr, en in tech_mapping.items():
            if fr in technical_variant:
                technical_variant = technical_variant.replace(fr, en)
        if technical_variant != query_lower:
            variants.append(technical_variant)
        
        # 3. Variantes par intention
        if 'how_to' in intents:
            variants.append(f"procédure {clean_query}")
            variants.append(f"étapes {clean_query}")
            variants.append(f"guide {clean_query}")
            variants.append(f"tutoriel {clean_query}")
        
        if 'configuration' in intents:
            variants.append(f"setup {clean_query}")
            variants.append(f"paramétrage {clean_query}")
            variants.append(f"configuration {clean_query}")
        
        if 'troubleshooting' in intents:
            variants.append(f"dépannage {clean_query}")
            variants.append(f"erreur {clean_query}")
            variants.append(f"problème {clean_query}")
            variants.append(f"solution {clean_query}")
        
        # 4. Variante avec domaine métier
        if business_area != 'general':
            variants.append(f"{business_area} {clean_query}")
        
        # 5. Variante avec mots-clés combinés
        if keywords:
            # Combinaison des 3 premiers mots-clés
            key_combo = ' '.join(keywords[:3])
            if key_combo and key_combo not in variants:
                variants.append(key_combo)
        
        # Retirer les doublons et vides
        variants = list(set([v.strip() for v in variants if v.strip()]))
        
        return variants[:10]  # Limiter à 10 variantes
    
    @staticmethod
    def _build_enhanced_query(normalized: str, intents: List[str], 
                             keywords: List[str], business_area: str) -> str:
        """Construit une requête enrichie pour la recherche"""
        enhanced_parts = []
        
        # Ajouter la requête normalisée
        if normalized:
            enhanced_parts.append(normalized)
        
        # Ajouter les mots-clés
        enhanced_parts.extend(keywords[:8])  # Limiter à 8 mots-clés
        
        # Ajouter des termes selon l'intention
        if 'how_to' in intents:
            enhanced_parts.extend(['procédure', 'étape', 'guide', 'tutoriel'])
        elif 'configuration' in intents:
            enhanced_parts.extend(['setup', 'paramétrage', 'installation', 'configuration'])
        elif 'troubleshooting' in intents:
            enhanced_parts.extend(['erreur', 'problème', 'solution', 'dépannage', 'fix'])
        elif 'reporting' in intents:
            enhanced_parts.extend(['rapport', 'analyse', 'statistique', 'export'])
        
        # Ajouter des termes selon le domaine
        if business_area != 'general':
            # Ajouter des termes spécifiques au domaine
            if business_area == 'finance':
                enhanced_parts.extend(['comptabilité', 'facturation', 'paiement'])
            elif business_area == 'sales':
                enhanced_parts.extend(['vente', 'client', 'commercial'])
            elif business_area == 'inventory':
                enhanced_parts.extend(['stock', 'entrepôt', 'article'])
        
        # Retirer les doublons et limiter la longueur
        unique_parts = list(set(enhanced_parts))
        return ' '.join(unique_parts[:20])  # Limiter à 20 termes
    
    @staticmethod
    def _determine_query_type(intents: List[str], business_area: str) -> str:
        """Détermine le type de requête pour l'adaptation du prompt"""
        if not intents:
            return "information_general"
        
        # Priorité aux intentions spécifiques
        if 'troubleshooting' in intents:
            return "troubleshooting"
        elif 'how_to' in intents:
            return "procedure"
        elif 'configuration' in intents:
            return "configuration"
        elif 'what_is' in intents:
            return "definition"
        elif 'comparison' in intents:
            return "comparison"
        elif 'best_practice' in intents:
            return "best_practice"
        elif 'reporting' in intents:
            return "reporting"
        
        return f"{business_area}_general"


# ============================================================================
# CLASSES DE BASE
# ============================================================================

@dataclass
class SearchResult:
    """Résultat d'une recherche vectorielle"""
    chunk_id: str
    text: str
    pages: List[int]
    section_title: str
    business_area: str
    similarity_score: float
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "pages": self.pages,
            "page_start": min(self.pages) if self.pages else 0,
            "page_end": max(self.pages) if self.pages else 0,
            "section_title": self.section_title,
            "business_area": self.business_area,
            "similarity_score": self.similarity_score,
            "metadata": self.metadata
        }


@dataclass
class RAGResponse:
    """Réponse complète du système RAG"""
    question: str
    answer: str
    search_results: List[SearchResult]
    sources: List[Dict[str, Any]]
    generation_time: float
    tokens_used: int
    confidence_score: float
    query_analysis: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [
                {
                    "pages": result.pages,
                    "section": result.section_title,
                    "business_area": result.business_area,
                    "similarity": result.similarity_score,
                    "excerpt": result.text[:200] + "..." if len(result.text) > 200 else result.text
                }
                for result in self.search_results
            ],
            "metadata": {
                "generation_time": self.generation_time,
                "tokens_used": self.tokens_used,
                "confidence_score": self.confidence_score,
                "total_sources": len(self.search_results),
                "query_intents": self.query_analysis.get("detected_intents", []) if self.query_analysis else [],
                "business_area": self.query_analysis.get("business_area", "general") if self.query_analysis else "general"
            }
        }
    
    def pretty_print(self):
        """Affiche la réponse de manière lisible"""
        print("\n" + "=" * 80)
        print("❓ QUESTION:")
        print(f"  {self.question}")
        
        if self.query_analysis:
            print(f"\n🔍 ANALYSE:")
            intents = self.query_analysis.get('detected_intents', [])
            area = self.query_analysis.get('business_area', 'general')
            if intents:
                print(f"  Intentions: {', '.join(intents)}")
            print(f"  Domaine: {area}")
        
        print("\n" + "=" * 80)
        print("🤖 RÉPONSE:")
        print(f"  {self.answer}")
        
        print("\n" + "=" * 80)
        print("📚 SOURCES (pages):")
        for i, result in enumerate(self.search_results[:3]):  # Top 3 sources
            pages_str = f"{result.pages[0]}" if len(result.pages) == 1 else f"{result.pages[0]}-{result.pages[-1]}"
            print(f"  {i+1}. Pages {pages_str} | {result.section_title}")
            print(f"     Domaine: {result.business_area} | Similarité: {result.similarity_score:.3f}")
            excerpt = result.text[:100] + "..." if len(result.text) > 100 else result.text
            print(f"     Extrait: {excerpt}")
        print("=" * 80)


# ============================================================================
# ADAPTATEUR POUR FAD GENERATOR
# ============================================================================

class BCKnowledgeRetriever:
    """Adaptateur pour récupérer des connaissances BC pour le FAD Generator"""
    
    def __init__(self, rag_system):
        self.rag = rag_system
        
    def get_bc_knowledge_for_section(self, section_title: str, client_context: str, 
                                    max_results: int = 3) -> List[Dict[str, Any]]:
        """
        Récupère des connaissances BC pertinentes pour une section de FAD
        
        Args:
            section_title: Titre de la section FAD (ex: "Principales règles de gestion")
            client_context: Contexte client extrait des notes
            max_results: Nombre max de résultats
        
        Returns:
            Liste de connaissances BC structurées
        """
        # 1. Générer des requêtes pertinentes selon la section
        search_queries = self._generate_fad_queries(section_title, client_context)
        
        all_results = []
        
        # 2. Rechercher pour chaque requête
        for query in search_queries[:4]:  # Max 4 requêtes
            try:
                # Recherche vectorielle (sans génération Groq)
                search_results = self.rag.search_similar_chunks(
                    query, 
                    top_k=max_results * 2  # Prendre plus pour filtrer après
                )
                
                # Convertir en format FAD
                for result in search_results:
                    knowledge = self._format_for_fad(result, section_title, query)
                    all_results.append(knowledge)
                    
            except Exception as e:
                print(f"⚠️ Erreur recherche FAD pour '{query}': {e}")
                continue
        
        # 3. Dédupliquer et trier
        unique_results = self._deduplicate_knowledge(all_results)
        
        # 4. Filtrer par pertinence pour la section
        filtered_results = self._filter_by_section_relevance(unique_results, section_title)
        
        return filtered_results[:max_results]
    
    def _generate_fad_queries(self, section_title: str, client_context: str) -> List[str]:
        """Génère des requêtes pertinentes pour la section FAD"""
        
        # Mapping des requêtes par type de section FAD
        SECTION_QUERIES = {
            "Contexte et hypothèses": [
                "business context implementation",
                "project scope definition",
                "client requirements analysis",
                "implementation planning",
                "project assumptions risks",
                "configuration initial setup",
                "pre-requisites installation",
                "environment preparation"
            ],
            "Principales règles de gestion": [
                "business rules configuration",
                "workflow setup approval processes",
                "validation rules enforcement",
                "compliance requirements setup",
                "policy implementation procedures",
                "approval chain configuration",
                "validation workflow setup",
                "business logic implementation"
            ],
            "Documents et statistiques": [
                "document management setup",
                "report configuration statistics",
                "dashboard creation KPI setup",
                "document templates setup",
                "statistical reporting tools",
                "Excel export configuration",
                "report customization options",
                "document storage management"
            ],
            "Volume des données": [
                "data volume management",
                "performance optimization scalability",
                "system capacity planning",
                "data migration planning",
                "database optimization strategies",
                "transaction volume handling",
                "data retention policies",
                "system performance tuning"
            ],
            "Écarts critiques et interfaces": [
                "gap analysis solutions",
                "system integration interfaces",
                "API configuration setup",
                "data synchronization processes",
                "interoperability requirements",
                "limitations workarounds",
                "integration patterns best practices",
                "interface configuration setup"
            ]
        }
        
        # Requêtes de base pour la section
        queries = SECTION_QUERIES.get(section_title, [section_title.lower()])
        
        # Extraire des mots-clés du contexte client
        from collections import Counter
        import re
        
        # Mots techniques BC à chercher
        bc_terms = ["achat", "vente", "stock", "facture", "commande", "projet", 
                   "budget", "qualité", "approbation", "workflow", "configuration",
                   "fournisseur", "client", "devis", "paiement", "réception",
                   "contrôle", "validation", "imputation", "reporting"]
        
        # Vérifier si ces termes sont dans le contexte
        client_lower = client_context.lower()
        for term in bc_terms:
            if term in client_lower:
                queries.append(f"{term} configuration business central")
                queries.append(f"{term} best practices dynamics 365")
                queries.append(f"{term} setup parameters")
        
        # Ajouter la section en français et anglais
        queries.append(section_title.lower() + " business central")
        queries.append(section_title.lower() + " dynamics 365")
        
        # Ajouter des termes génériques liés à la section
        if "règles" in section_title.lower():
            queries.extend(["business rules", "validation rules", "approval rules"])
        elif "documents" in section_title.lower():
            queries.extend(["document management", "file handling", "attachment setup"])
        elif "volume" in section_title.lower():
            queries.extend(["data management", "performance optimization", "scalability"])
        elif "écarts" in section_title.lower():
            queries.extend(["limitations", "constraints", "integration challenges"])
        
        return queries
    
    def _format_for_fad(self, search_result, section_title: str, query: str) -> Dict[str, Any]:
        """Formate un résultat de recherche pour le FAD Generator"""
        
        # Extraire le type de connaissance
        knowledge_type = self._classify_knowledge_type(search_result.text, section_title)
        
        # Générer un résumé orienté consultant
        summary = self._generate_consultant_summary(search_result.text, section_title)
        
        return {
            "content": summary,
            "original_content": search_result.text[:500],  # Limiter pour éviter trop long
            "metadata": {
                "page": min(search_result.pages) if search_result.pages else 0,
                "page_start": min(search_result.pages) if search_result.pages else 0,
                "page_end": max(search_result.pages) if search_result.pages else 0,
                "section": search_result.section_title,
                "business_area": search_result.business_area,
                "similarity_score": search_result.similarity_score,
                "knowledge_type": knowledge_type,
                "source_query": query
            },
            "relevance_score": self._calculate_fad_relevance(search_result, section_title)
        }
    
    def _classify_knowledge_type(self, text: str, section_title: str) -> str:
        """Classe le type de connaissance"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ["étape", "procédure", "comment", "guide", "tutoriel", "steps"]):
            return "procedure"
        elif any(word in text_lower for word in ["paramètre", "configurer", "setup", "option", "setting", "configuration"]):
            return "configuration"
        elif any(word in text_lower for word in ["erreur", "problème", "solution", "dépanner", "troubleshoot", "fix"]):
            return "troubleshooting"
        elif any(word in text_lower for word in ["meilleure pratique", "conseil", "recommandation", "best practice", "tip", "recommendation"]):
            return "best_practice"
        elif any(word in text_lower for word in ["limitation", "attention", "risque", "éviter", "warning", "caution", "limitation"]):
            return "warning"
        elif any(word in text_lower for word in ["exemple", "example", "cas", "case study", "scénario", "scenario"]):
            return "example"
        else:
            return "information"
    
    def _generate_consultant_summary(self, text: str, section_title: str) -> str:
        """Génère un résumé orienté consultant"""
        
        # Nettoyer le texte
        clean_text = re.sub(r'\s+', ' ', text).strip()
        
        # Limiter la taille
        if len(clean_text) > 300:
            # Trouver une coupure naturelle après ~250 caractères
            if len(clean_text) > 250:
                cut_point = clean_text[:250].rfind('. ')
                if cut_point > 100:
                    summary = clean_text[:cut_point + 1]
                else:
                    summary = clean_text[:247] + '...'
            else:
                summary = clean_text
        else:
            summary = clean_text
        
        # Ajouter un préfixe selon le type de section et de connaissance
        knowledge_type = self._classify_knowledge_type(text, section_title)
        
        prefixes = {
            "procedure": "📋 **Procédure BC** : ",
            "configuration": "⚙️ **Configuration** : ",
            "troubleshooting": "🔧 **Solution** : ",
            "best_practice": "⭐ **Best practice** : ",
            "warning": "⚠️ **Attention** : ",
            "example": "📝 **Exemple** : ",
            "information": "📚 **Référence BC** : "
        }
        
        prefix = prefixes.get(knowledge_type, "📚 **Information BC** : ")
        
        # Pour certaines sections, ajuster le préfixe
        if section_title == "Principales règles de gestion":
            if knowledge_type == "procedure":
                prefix = "📋 **Règle d'implémentation** : "
            elif knowledge_type == "configuration":
                prefix = "⚙️ **Paramètre règle** : "
                
        elif section_title == "Contexte et hypothèses":
            if knowledge_type == "configuration":
                prefix = "🎯 **Configuration initiale** : "
            elif knowledge_type == "best_practice":
                prefix = "⭐ **Recommandation contexte** : "
                
        elif section_title == "Écarts critiques et interfaces":
            if knowledge_type == "warning":
                prefix = "🚫 **Limitation connue** : "
            elif knowledge_type == "troubleshooting":
                prefix = "🔧 **Solution écart** : "
        
        return prefix + summary
    
    def _calculate_fad_relevance(self, result, section_title: str) -> float:
        """Calcule la pertinence pour le FAD Generator"""
        base_score = result.similarity_score
        
        # Bonus pour correspondance de domaine
        section_lower = section_title.lower()
        result_area_lower = result.business_area.lower()
        
        # Mapping des domaines aux sections
        domain_to_section = {
            "finance": ["contexte", "règles", "documents", "écarts"],
            "sales": ["contexte", "règles", "documents"],
            "purchasing": ["contexte", "règles", "documents", "volume"],
            "inventory": ["règles", "documents", "volume", "écarts"],
            "manufacturing": ["règles", "volume", "écarts"],
            "administration": ["contexte", "règles"],
            "project": ["contexte", "règles", "volume"],
            "reporting": ["documents", "statistiques"]
        }
        
        # Vérifier si le domaine correspond à la section
        if result_area_lower in domain_to_section:
            if any(section_keyword in section_lower for section_keyword in domain_to_section[result_area_lower]):
                base_score += 0.2
        
        # Bonus pour section correspondante
        if section_lower in result.section_title.lower() or result.section_title.lower() in section_lower:
            base_score += 0.3
        
        # Bonus pour type de connaissance pertinent
        knowledge_type = self._classify_knowledge_type(result.text, section_title)
        if knowledge_type in ["procedure", "best_practice", "configuration"]:
            base_score += 0.15
        elif knowledge_type == "warning" and "écarts" in section_lower:
            base_score += 0.2
        
        return min(1.0, base_score)
    
    def _deduplicate_knowledge(self, results: List[Dict]) -> List[Dict]:
        """Déduplique les connaissances"""
        seen = set()
        unique = []
        
        for result in results:
            # Créer une signature basée sur le contenu et la page
            content_key = f"{result['content'][:50]}_{result['metadata'].get('page', 0)}"
            if content_key not in seen:
                seen.add(content_key)
                unique.append(result)
        
        # Trier par score de pertinence
        return sorted(unique, key=lambda x: x["relevance_score"], reverse=True)
    
    def _filter_by_section_relevance(self, results: List[Dict], section_title: str) -> List[Dict]:
        """Filtre les résultats par pertinence pour la section"""
        
        # Mots-clés par section pour le filtrage
        SECTION_KEYWORDS = {
            "Contexte et hypothèses": ["contexte", "hypothèse", "scénario", "plan", "objectif", 
                                       "portée", "pré-requis", "installation", "environnement",
                                       "initial", "setup", "configuration de base"],
            "Principales règles de gestion": ["règle", "doit", "oblige", "interdit", "validation", 
                                             "approbation", "workflow", "politique", "procédure",
                                             "business rule", "validation rule", "approval chain"],
            "Documents et statistiques": ["document", "rapport", "état", "statistique", "kpi", 
                                         "tableau", "dashboard", "export", "template", "modèle",
                                         "reporting", "analyse", "indicateur"],
            "Volume des données": ["volume", "performance", "optimisation", "données", "capacité", 
                                  "charge", "scalabilité", "transaction", "base de données",
                                  "data management", "performance tuning", "capacity planning"],
            "Écarts critiques et interfaces": ["écart", "interface", "intégration", "api", 
                                              "connecteur", "limitation", "contrainte", "gap",
                                              "synchronisation", "interopérabilité", "limite"]
        }
        
        keywords = SECTION_KEYWORDS.get(section_title, [])
        section_lower = section_title.lower()
        
        if not keywords:
            return results
        
        filtered = []
        for result in results:
            content_lower = result["content"].lower()
            
            # Vérifier si contient des mots-clés de la section
            keyword_match = any(keyword in content_lower for keyword in keywords)
            
            # Vérifier la correspondance du domaine
            domain_match = False
            result_area = result["metadata"].get("business_area", "").lower()
            
            if "achat" in section_lower or "achat" in content_lower:
                domain_match = result_area in ["purchasing", "finance", "inventory"]
            elif "vente" in section_lower or "vente" in content_lower:
                domain_match = result_area in ["sales", "finance"]
            elif "stock" in section_lower or "inventory" in content_lower:
                domain_match = result_area in ["inventory", "purchasing"]
            elif "projet" in section_lower:
                domain_match = result_area in ["project", "administration"]
            
            # Accepter si correspondance de mot-clé OU de domaine
            if keyword_match or domain_match:
                filtered.append(result)
        
        # Si pas assez de résultats filtrés, prendre les meilleurs sans filtre
        if len(filtered) < 2:
            filtered = results[:3]
        
        return filtered


# ============================================================================
# SYSTÈME RAG PRINCIPAL
# ============================================================================

class BusinessCentralRAGSystem:
    """Système RAG intelligent pour la documentation Business Central"""
    
    def __init__(self, config_path: str = None):
        """
        Initialise le système RAG
        
        Args:
            config_path: Chemin vers le fichier de configuration (optionnel)
        """
        # Charger la configuration
        if config_path and os.path.exists(config_path):
            self.config = self._load_config(config_path)
        else:
            self.config = self._get_default_config()
        
        # Initialiser les composants
        self.embedding_model = None
        self.vector_index = None
        self.chunks_metadata = []
        self.groq_client = None
        
        # Charger le modèle d'embedding
        self._load_embedding_model()
        
        # Initialiser Groq
        self._initialize_groq()
        
        # Initialiser le retriever pour FAD Generator
        self.fad_retriever = BCKnowledgeRetriever(self)
        
        # Cache pour les requêtes fréquentes
        self.query_cache = {}
        self.cache_size = 100
        
        # Statistiques
        self.stats = {
            "total_queries": 0,
            "successful_retrievals": 0,
            "failed_retrievals": 0,
            "avg_generation_time": 0,
            "avg_sources_per_query": 0,
            "cache_hits": 0
        }
        
        logger.info("Système RAG Business Central intelligent initialisé")
    
    def _load_config(self, config_path: str) -> Dict:
        """Charge la configuration YAML"""
        if not os.path.exists(config_path):
            logger.warning(f"Fichier de configuration non trouvé: {config_path}")
            return self._get_default_config()
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Configuration chargée depuis: {config_path}")
        return config
    
    def _get_default_config(self) -> Dict:
        """Retourne la configuration par défaut COMPLÈTE"""
        return {
            "rag_system": {
                "embedding_model": "dangvantuan/sentence-camembert-base",
                "groq": {
                    "model": "llama-3.1-8b-instant",
                    "temperature": 0.1,
                    "max_tokens": 1024,
                    "top_p": 0.9
                },
                "retrieval": {
                    "top_k": 5,
                    "similarity_threshold": 0.5,
                    "rerank_enabled": False,
                    "enable_query_expansion": True,
                    "max_variants": 3
                },
                "generation": {
                    "enable_context_adaptation": True,
                    "max_context_chunks": 3
                },
                "cache": {
                    "enabled": True,
                    "max_size": 100,
                    "ttl_seconds": 3600
                }
            }
        }
    
    def _load_embedding_model(self):
        """Charge le modèle d'embedding"""
        model_name = self.config["rag_system"].get("embedding_model", 
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        
        try:
            logger.info(f"Chargement du modèle d'embedding: {model_name}")
            self.embedding_model = SentenceTransformer(model_name)
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            logger.info(f"Modèle d'embedding chargé - dimension: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle d'embedding: {e}")
            raise
    
    def _initialize_groq(self):
        """Initialise le client Groq"""
        if not HAVE_GROQ:
            logger.error("Groq n'est pas installé. Installation: pip install groq")
            return
        
        # Vérifier la clé API
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            logger.warning("GROQ_API_KEY non trouvée dans les variables d'environnement")
            logger.info("Veuillez définir votre clé API: export GROQ_API_KEY='votre-cle'")
            return
        
        try:
            self.groq_client = Groq(api_key=api_key)
            logger.info("Client Groq initialisé avec succès")
            
            # Tester la connexion
            test_response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": "Test"}],
                model=self.config["rag_system"]["groq"]["model"],
                max_tokens=10
            )
            logger.info(f"Connexion Groq testée - Modèle: {test_response.model}")
            
        except Exception as e:
            logger.error(f"Erreur lors de l'initialisation de Groq: {e}")
            self.groq_client = None
    
    def load_vector_index(self, vector_db_path: str):
        """
        Charge l'index vectoriel et les métadonnées
        
        Args:
            vector_db_path: Chemin vers le répertoire vector_db
        """
        logger.info(f"Chargement de l'index vectoriel depuis: {vector_db_path}")
        
        if not os.path.exists(vector_db_path):
            logger.error(f"Répertoire vector_db non trouvé: {vector_db_path}")
            return False
        
        try:
            # Chercher automatiquement l'index
            self._autoload_index(vector_db_path)
            
            if self.vector_index is not None:
                logger.info(f"Index vectoriel chargé: {len(self.chunks_metadata)} chunks disponibles")
                return True
            else:
                logger.error("Échec du chargement de l'index vectoriel")
                return False
                
        except Exception as e:
            logger.error(f"Erreur lors du chargement de l'index: {e}")
            return False
    
    def _load_faiss_index(self, index_path: str, metadata_path: Optional[str] = None):
        """Charge un index FAISS"""
        if not HAVE_FAISS:
            raise ImportError("FAISS n'est pas installé")
        
        try:
            # Charger l'index FAISS
            self.vector_index = faiss.read_index(index_path)
            logger.info(f"Index FAISS chargé: {self.vector_index.ntotal} vecteurs")
            
            # Charger les métadonnées
            if metadata_path is None:
                # Chercher automatiquement le fichier de métadonnées
                base_name = os.path.splitext(index_path)[0]
                metadata_path = f"{base_name}_metadata.pkl"
            
            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    metadata_data = pickle.load(f)
                
                self.chunks_metadata = metadata_data.get("chunks_metadata", [])
                index_metadata = metadata_data.get("index_metadata", {})
                
                logger.info(f"Métadonnées chargées: {len(self.chunks_metadata)} chunks")
                logger.info(f"Distribution: {index_metadata.get('statistics', {}).get('business_areas_distribution', {})}")
            else:
                logger.warning(f"Fichier de métadonnées non trouvé: {metadata_path}")
                
        except Exception as e:
            logger.error(f"Erreur lors du chargement de l'index FAISS: {e}")
            raise
    
    def _load_chroma_index(self, chroma_dir: str, metadata_path: Optional[str] = None):
        """Charge un index ChromaDB"""
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Charger ChromaDB
            chroma_client = chromadb.PersistentClient(
                path=chroma_dir,
                settings=Settings(anonymized_telemetry=False)
            )
            
            collection = chroma_client.get_collection("business_central_docs")
            
            # Stocker la collection
            self.chroma_collection = collection
            self.vector_index = collection
            
            # Charger les métadonnées
            if metadata_path is None:
                metadata_files = [f for f in os.listdir(os.path.dirname(chroma_dir)) 
                                if f.endswith("_chroma_metadata.pkl")]
                if metadata_files:
                    metadata_path = os.path.join(os.path.dirname(chroma_dir), metadata_files[0])
            
            if metadata_path and os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    metadata_data = pickle.load(f)
                
                self.chunks_metadata = metadata_data.get("chunks_metadata", [])
                logger.info(f"Métadonnées ChromaDB chargées: {len(self.chunks_metadata)} chunks")
            else:
                # Extraire les métadonnées de ChromaDB
                results = collection.get(include=["metadatas", "documents"])
                self.chunks_metadata = []
                for i, (doc, meta) in enumerate(zip(results["documents"], results["metadatas"])):
                    self.chunks_metadata.append({
                        "id": results["ids"][i],
                        "text": doc,
                        "page_start": meta.get("page_start", 0),
                        "page_end": meta.get("page_end", 0),
                        "section_title": meta.get("section_title", ""),
                        "business_area": meta.get("business_area", "")
                    })
                
                logger.info(f"Métadonnées extraites de ChromaDB: {len(self.chunks_metadata)} chunks")
            
            logger.info(f"Index ChromaDB chargé: {collection.count()} documents")
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement de ChromaDB: {e}")
            raise
    
    def _autoload_index(self, base_path: str):
        """Charge automatiquement l'index le plus récent"""
        if not os.path.exists(base_path):
            logger.error(f"Répertoire non trouvé: {base_path}")
            return
        
        # Chercher les fichiers d'index
        faiss_files = list(Path(base_path).glob("*.faiss"))
        chroma_dirs = list(Path(base_path).glob("chroma_db"))
        
        if faiss_files:
            latest_faiss = max(faiss_files, key=lambda x: x.stat().st_mtime)
            metadata_file = latest_faiss.with_name(f"{latest_faiss.stem}_metadata.pkl")
            
            self._load_faiss_index(str(latest_faiss), str(metadata_file))
            
        elif chroma_dirs:
            self._load_chroma_index(str(chroma_dirs[0]))
            
        else:
            logger.error(f"Aucun index vectoriel trouvé dans {base_path}")
    
    def _search_with_query(self, query: str, top_k: int, threshold: float) -> List[SearchResult]:
        """Recherche avec une requête spécifique"""
        if not query.strip():
            return []
        
        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]
        
        if isinstance(self.vector_index, faiss.Index):
            distances, indices = self.vector_index.search(
                query_embedding.reshape(1, -1), 
                min(top_k * 2, self.vector_index.ntotal)
            )
            
            results = []
            for i, (similarity, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.chunks_metadata) and similarity >= threshold:
                    chunk_meta = self.chunks_metadata[idx]
                    
                    result = SearchResult(
                        chunk_id=chunk_meta.get("id", f"chunk_{idx}"),
                        text=chunk_meta.get("text", ""),
                        pages=list(range(
                            chunk_meta.get("page_start", 0),
                            chunk_meta.get("page_end", chunk_meta.get("page_start", 0)) + 1
                        )),
                        section_title=chunk_meta.get("section_title", ""),
                        business_area=chunk_meta.get("business_area", ""),
                        similarity_score=float(similarity),
                        metadata=chunk_meta
                    )
                    results.append(result)
            
            return results
        
        elif hasattr(self, 'chroma_collection'):
            try:
                results = self.chroma_collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"]
                )
                
                search_results = []
                for i, (doc, meta, distance) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0]
                )):
                    similarity = 1.0 / (1.0 + distance) if distance > 0 else 1.0
                    
                    if similarity >= threshold:
                        result = SearchResult(
                            chunk_id=results["ids"][0][i],
                            text=doc,
                            pages=list(range(
                                meta.get("page_start", 0),
                                meta.get("page_end", meta.get("page_start", 0)) + 1
                            )),
                            section_title=meta.get("section_title", ""),
                            business_area=meta.get("business_area", ""),
                            similarity_score=similarity,
                            metadata=meta
                        )
                        search_results.append(result)
                
                return search_results
            except Exception as e:
                logger.error(f"Erreur ChromaDB: {e}")
                return []
        
        return []
    
    def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Déduplique les résultats basés sur le chunk_id"""
        seen_ids = set()
        unique_results = []
        
        for result in results:
            if result.chunk_id not in seen_ids:
                seen_ids.add(result.chunk_id)
                unique_results.append(result)
        
        return unique_results
    
    def search_similar_chunks(self, query: str, top_k: Optional[int] = None) -> List[SearchResult]:
        """
        Recherche intelligente des chunks les plus similaires
        Utilise l'enrichissement de requête et la recherche hybride
        """
        if top_k is None:
            top_k = self.config["rag_system"]["retrieval"]["top_k"]
        
        similarity_threshold = self.config["rag_system"]["retrieval"]["similarity_threshold"]
        enable_expansion = self.config["rag_system"]["retrieval"].get("enable_query_expansion", True)
        
        logger.debug(f"Recherche intelligente pour: '{query}'")
        
        # CORRECTION : Vérifier si le cache est configuré
        cache_enabled = False
        if "cache" in self.config.get("rag_system", {}):
            cache_enabled = self.config["rag_system"]["cache"].get("enabled", False)
        
        if cache_enabled:
            cache_key = f"search_{hash(query)}"
            if cache_key in self.query_cache:
                self.stats["cache_hits"] += 1
                logger.debug(f"Résultat trouvé dans le cache pour: '{query[:50]}...'")
                return self.query_cache[cache_key]
        
        # Enrichir la requête
        query_analysis = QueryEnhancer.enhance_query(query)
        logger.debug(f"Analyse requête: intentions={query_analysis['detected_intents']}, "
                   f"domaine={query_analysis['business_area']}, "
                   f"mots-clés={len(query_analysis['keywords'])}")
        
        all_results = []
        
        # 1. Recherche avec la requête originale
        original_results = self._search_with_query(
            query, top_k * 2, similarity_threshold
        )
        all_results.extend(original_results)
        logger.debug(f"Résultats requête originale: {len(original_results)}")
        
        # 2. Recherche avec expansion si activée
        if enable_expansion and query_analysis["enhanced_query"]:
            enhanced_results = self._search_with_query(
                query_analysis["enhanced_query"], 
                top_k, 
                similarity_threshold * 0.9  # Seuil plus bas pour les variantes
            )
            all_results.extend(enhanced_results)
            logger.debug(f"Résultats requête enrichie: {len(enhanced_results)}")
        
        # 3. Recherche avec les variantes (limitée)
        max_variants = self.config["rag_system"]["retrieval"].get("max_variants", 3)
        for i, variant in enumerate(query_analysis["search_variants"][:max_variants]):
            variant_results = self._search_with_query(
                variant, 
                top_k // 2, 
                similarity_threshold * 0.8
            )
            all_results.extend(variant_results)
            logger.debug(f"Résultats variante {i+1}: {len(variant_results)}")
        
        # Dédupliquer et trier
        unique_results = self._deduplicate_results(all_results)
        sorted_results = sorted(
            unique_results, 
            key=lambda x: x.similarity_score, 
            reverse=True
        )
        
        # Filtrer par domaine si pertinent
        if (query_analysis["business_area"] != "general" and 
            len(sorted_results) > top_k):
            
            domain_results = [
                r for r in sorted_results 
                if r.business_area == query_analysis["business_area"]
            ]
            
            if len(domain_results) >= top_k // 2:  # Si assez de résultats dans le domaine
                # Mixer résultats du domaine et autres
                mixed_results = domain_results[:top_k//2]
                other_results = [
                    r for r in sorted_results 
                    if r not in mixed_results
                ][:top_k//2]
                sorted_results = mixed_results + other_results
            else:
                sorted_results = sorted_results[:top_k]
        else:
            sorted_results = sorted_results[:top_k]
        
        logger.debug(f"Recherche terminée: {len(sorted_results)} résultats "
                   f"(sur {len(all_results)} bruts)")
        
        # Mettre en cache si activé
        if cache_enabled:
            if len(self.query_cache) >= self.cache_size:
                # Retirer le plus ancien
                oldest_key = next(iter(self.query_cache))
                del self.query_cache[oldest_key]
            self.query_cache[cache_key] = sorted_results
        
        # Mettre à jour les statistiques
        if sorted_results:
            self.stats["successful_retrievals"] += 1
        else:
            self.stats["failed_retrievals"] += 1
        
        return sorted_results
    
    def create_context_from_results(self, search_results: List[SearchResult], 
                                   query_analysis: Optional[Dict] = None) -> str:
        """
        Crée un contexte structuré à partir des résultats de recherche
        Adapte le contexte selon l'analyse de la requête
        """
        if not search_results:
            return "Aucune information pertinente trouvée dans la documentation."
        
        max_chunks = self.config["rag_system"]["generation"].get("max_context_chunks", 3)
        chunks_to_include = search_results[:max_chunks]
        
        context_parts = []
        context_parts.append("CONTEXTE DE LA DOCUMENTATION BUSINESS CENTRAL:")
        context_parts.append("=" * 60)
        
        for i, result in enumerate(chunks_to_include):
            pages_str = f"Page {result.pages[0]}" if len(result.pages) == 1 else f"Pages {result.pages[0]}-{result.pages[-1]}"
            
            context_part = f"""
[Source {i+1} - {pages_str}]
Section: {result.section_title}
Domaine: {result.business_area}
Similarité: {result.similarity_score:.3f}

{result.text}

"""
            context_parts.append(context_part)
        
        # Ajouter des instructions adaptatives
        if query_analysis:
            intents = query_analysis.get("detected_intents", [])
            query_type = query_analysis.get("query_type", "information_general")
            
            instructions = "\nINSTRUCTIONS POUR LA RÉPONSE:\n"
            
            if query_type == "procedure" or "how_to" in intents:
                instructions += """- Fournir une procédure étape par étape
- Numéroter les étapes clairement
- Mentionner les menus/onglets spécifiques
- Inclure les pages sources pour chaque étape importante\n"""
            
            elif query_type == "troubleshooting":
                instructions += """- Identifier les causes possibles du problème
- Proposer des solutions étape par étape
- Mentionner les paramètres à vérifier
- Inclure les pages du guide de dépannage\n"""
            
            elif query_type == "configuration":
                instructions += """- Décrire les paramètres à configurer
- Mentionner les chemins dans les menus
- Expliquer les options disponibles
- Donner des exemples de valeurs si présentes\n"""
            
            else:
                instructions += """- Fournir une réponse complète mais concise
- Structurer avec des paragraphes clairs
- Mentionner les pages sources pour les informations clés
- Utiliser des listes à puces si plusieurs points\n"""
            
            context_parts.append(instructions)
        
        context_parts.append("\nIMPORTANT: Réponds UNIQUEMENT à partir des informations ci-dessus.")
        context_parts.append("Si certaines informations manquent, réponds avec ce qui est disponible.")
        
        return "\n".join(context_parts)
    
    def _generate_adaptive_system_prompt(self, query_analysis: Dict) -> str:
        """Génère un prompt système adapté à la requête"""
        intents = query_analysis.get("detected_intents", [])
        business_area = query_analysis.get("business_area", "general")
        query_type = query_analysis.get("query_type", "information_general")
        
        base_prompt = "Tu es un expert Dynamics 365 Business Central. "
        
        # Adapter selon le type de requête
        if query_type == "procedure":
            base_prompt += """Tu fournis des procédures détaillées et pratiques.
            Structure tes réponses avec des étapes numérotées.
            Mentionne les chemins de navigation précis dans l'interface.
            Inclus les raccourcis et astuces pratiques.\n"""
        
        elif query_type == "troubleshooting":
            base_prompt += """Tu es spécialisé en dépannage et résolution de problèmes.
            Identifie les causes racines possibles.
            Propose des solutions étape par étape vérifiables.
            Mentionne les logs et messages d'erreur pertinents.\n"""
        
        elif query_type == "configuration":
            base_prompt += """Tu es expert en paramétrage et configuration.
            Explique les options techniques de manière claire.
            Mentionne les dépendances entre paramètres.
            Donne des valeurs recommandées quand c'est pertinent.\n"""
        
        elif query_type == "definition":
            base_prompt += """Tu expliques les concepts de manière pédagogique.
            Donne des définitions claires et complètes.
            Fournis des exemples concrets d'utilisation.
            Compare avec des concepts similaires si pertinent.\n"""
        
        # Adapter selon le domaine
        if business_area == "finance":
            base_prompt += """Tu es spécialisé en comptabilité et finance.
            Utilise la terminologie comptable correcte.
            Mentionne les impacts sur les états financiers.
            Respecte les normes comptables.\n"""
        
        elif business_area == "sales":
            base_prompt += """Tu es spécialisé en vente et relation client.
            Utilise la terminologie commerciale appropriée.
            Mentionne les processus de vente standards.
            Inclus les meilleures pratiques commerciales.\n"""
        
        elif business_area == "inventory":
            base_prompt += """Tu es spécialisé en gestion des stocks.
            Utilise la terminologie logistique appropriée.
            Mentionne les méthodes de valorisation des stocks.
            Inclus les indicateurs de performance logistique.\n"""
        
        # Règles générales
        base_prompt += """
RÈGLES STRICTES:
1. Réponds UNIQUEMENT à partir du contexte fourni
2. Ne pas inventer, extrapoler ou deviner
3. Si l'information est partiellement disponible, réponds avec ce qui est disponible
4. Mentionne les pages sources entre parenthèses (ex: Page 123)
5. Structure ta réponse pour qu'elle soit facile à comprendre
6. Adapte ton langage au type de question
7. Sois précis et factuel
8. Évite les formulations vagues
"""
        
        return base_prompt
    
    def generate_answer_with_groq(self, question: str, context: str, 
                                query_analysis: Dict) -> Tuple[str, Dict]:
        """
        Génère une réponse intelligente avec Groq
        """
        if self.groq_client is None:
            return "Erreur: Client Groq non initialisé. Vérifiez votre clé API.", {}
        
        # Générer le prompt adaptatif
        system_prompt = self._generate_adaptive_system_prompt(query_analysis)
        
        # Construire le message utilisateur contextuel
        user_message = self._build_contextual_user_message(question, context, query_analysis)
        
        import time
        start_time = time.time()
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                model=self.config["rag_system"]["groq"]["model"],
                temperature=self.config["rag_system"]["groq"]["temperature"],
                max_tokens=self.config["rag_system"]["groq"]["max_tokens"],
                top_p=self.config["rag_system"]["groq"]["top_p"]
            )
            
            generation_time = time.time() - start_time
            answer = response.choices[0].message.content
            
            metadata = {
                "generation_time": generation_time,
                "tokens_used": response.usage.total_tokens if hasattr(response, 'usage') else 0,
                "model": response.model,
                "finish_reason": response.choices[0].finish_reason,
                "query_intents": query_analysis.get("detected_intents", []),
                "business_area": query_analysis.get("business_area", "general"),
                "query_type": query_analysis.get("query_type", "information_general")
            }
            
            logger.info(f"Réponse générée en {generation_time:.2f}s - {metadata['tokens_used']} tokens")
            
            return answer, metadata
            
        except Exception as e:
            logger.error(f"Erreur lors de la génération avec Groq: {e}")
            return f"Erreur lors de la génération de la réponse: {str(e)}", {}
    
    def _build_contextual_user_message(self, question: str, context: str, 
                                     query_analysis: Dict) -> str:
        """Construit un message utilisateur contextuel"""
        intents = query_analysis.get("detected_intents", [])
        keywords = query_analysis.get("keywords", [])
        business_area = query_analysis.get("business_area", "general")
        
        message = f"{context}\n\n"
        message += "QUESTION DE L'UTILISATEUR:\n"
        message += f"{question}\n\n"
        
        message += "INFORMATIONS CONTEXTUELLES:\n"
        message += f"- Type de question: {', '.join(intents) if intents else 'Information générale'}\n"
        message += f"- Domaine concerné: {business_area}\n"
        if keywords:
            message += f"- Concepts clés: {', '.join(keywords[:5])}\n"
        
        message += "\nFORMAT ATTENDU DE LA RÉPONSE:\n"
        
        # Format adaptatif selon le type de question
        query_type = query_analysis.get("query_type", "information_general")
        
        if query_type == "procedure":
            message += """- Titre clair de la procédure
- Liste numérotée des étapes
- Détails techniques pour chaque étape
- Références aux pages sources
- Conseils pratiques et astuces\n"""
        
        elif query_type == "troubleshooting":
            message += """- Description du problème
- Causes possibles identifiées
- Solutions étape par étape
- Vérifications recommandées
- Pages de référence pour le dépannage\n"""
        
        elif query_type == "configuration":
            message += """- Paramètres à configurer
- Valeurs recommandées
- Chemins de navigation
- Dépendances entre paramètres
- Pages du guide de configuration\n"""
        
        else:
            message += """- Réponse structurée et complète
- Informations factuelles et précises
- Références aux pages sources
- Explications claires et accessibles\n"""
        
        return message
    
    def verify_answer_against_sources(self, answer: str, search_results: List[SearchResult]) -> float:
        """
        Vérifie que la réponse est basée sur les sources
        Version améliorée avec analyse sémantique
        """
        if not answer or not search_results:
            return 0.0
        
        answer_lower = answer.lower()
        
        # 1. Vérifier les références aux pages
        page_references = 0
        page_mentions = 0
        for result in search_results:
            for page in result.pages:
                if f"page {page}" in answer_lower or f"pages {page}" in answer_lower:
                    page_references += 1
                if str(page) in answer_lower:
                    page_mentions += 1
        
        # 2. Vérifier les mots-clés des sources
        source_keywords = set()
        for result in search_results:
            # Mots du titre
            if result.section_title:
                title_words = result.section_title.lower().split()
                source_keywords.update([w for w in title_words if len(w) > 3])
            
            # Mots du domaine
            if result.business_area:
                source_keywords.add(result.business_area)
        
        keyword_matches = 0
        for keyword in source_keywords:
            if keyword in answer_lower:
                keyword_matches += 1
        
        # 3. Vérifier la structure de la réponse
        has_structure = any(marker in answer_lower for marker in 
                           ["étape", "premièrement", "ensuite", "finalement", "1.", "2.", "3."])
        
        # 4. Vérifier l'absence d'aveu d'ignorance
        has_disclaimer = any(phrase in answer_lower for phrase in 
                            ["je ne sais pas", "pas disponible", "non trouvé", "aucune information"])
        
        # Calcul du score de confiance
        confidence = 0.0
        
        # Points pour les références aux pages
        if page_references > 0:
            confidence += min(0.4, page_references * 0.1)
        elif page_mentions > 0:
            confidence += min(0.2, page_mentions * 0.05)
        
        # Points pour les mots-clés correspondants
        if keyword_matches > 0:
            confidence += min(0.3, keyword_matches * 0.05)
        
        # Points pour la structure
        if has_structure:
            confidence += 0.1
        
        # Pénalité pour les désaveux
        if has_disclaimer:
            confidence -= 0.2
        
        # Base de confiance
        confidence = max(0.0, min(1.0, confidence + 0.2))
        
        logger.debug(f"Vérification réponse: confiance={confidence:.2f}, "
                   f"références pages={page_references}, mots-clés={keyword_matches}")
        
        return confidence
    
    def ask_question(self, question: str, verbose: bool = True) -> RAGResponse:
        """
        Point d'entrée principal : pose une question au système RAG intelligent
        """
        logger.info(f"Question reçue: '{question}'")
        self.stats["total_queries"] += 1
        
        # 1. Analyser et enrichir la question
        query_analysis = QueryEnhancer.enhance_query(question)
        
        if verbose:
            print(f"\n🔍 ANALYSE DE LA QUESTION:")
            print(f"   '{question}'")
            if query_analysis['detected_intents']:
                print(f"   Intentions: {', '.join(query_analysis['detected_intents'])}")
            print(f"   Domaine: {query_analysis['business_area']}")
            if query_analysis['keywords']:
                print(f"   Mots-clés: {', '.join(query_analysis['keywords'][:5])}")
        
        # 2. Recherche vectorielle intelligente
        search_results = self.search_similar_chunks(question)
        
        if not search_results:
            logger.warning(f"Aucun résultat trouvé pour: '{question}'")
            return RAGResponse(
                question=question,
                answer="Je n'ai pas trouvé d'informations spécifiques sur ce sujet dans la documentation Business Central.",
                search_results=[],
                sources=[],
                generation_time=0,
                tokens_used=0,
                confidence_score=0.0,
                query_analysis=query_analysis
            )
        
        if verbose:
            print(f"\n🔍 {len(search_results)} SOURCE(S) TROUVÉE(S):")
            for i, result in enumerate(search_results[:3]):
                pages_str = f"{result.pages[0]}" if len(result.pages) == 1 else f"{result.pages[0]}-{result.pages[-1]}"
                print(f"  {i+1}. Pages {pages_str} | {result.section_title}")
                print(f"     Domaine: {result.business_area} | Similarité: {result.similarity_score:.3f}")
        
        # 3. Création du contexte adaptatif
        context = self.create_context_from_results(search_results, query_analysis)
        
        # 4. Génération avec Groq adaptative
        answer, generation_metadata = self.generate_answer_with_groq(
            question, context, query_analysis
        )
        
        # 5. Vérification de la réponse
        confidence = self.verify_answer_against_sources(answer, search_results)
        
        # 6. Préparer les sources
        sources = []
        for result in search_results:
            sources.append({
                "pages": result.pages,
                "section": result.section_title,
                "business_area": result.business_area,
                "similarity": result.similarity_score,
                "excerpt": result.text[:150] + "..." if len(result.text) > 150 else result.text
            })
        
        # 7. Mettre à jour les statistiques
        self.stats["avg_generation_time"] = (
            (self.stats["avg_generation_time"] * (self.stats["total_queries"] - 1) + 
             generation_metadata.get("generation_time", 0)) / self.stats["total_queries"]
        )
        self.stats["avg_sources_per_query"] = (
            (self.stats["avg_sources_per_query"] * (self.stats["total_queries"] - 1) + 
             len(search_results)) / self.stats["total_queries"]
        )
        
        # 8. Créer la réponse RAG
        response = RAGResponse(
            question=question,
            answer=answer,
            search_results=search_results,
            sources=sources,
            generation_time=generation_metadata.get("generation_time", 0),
            tokens_used=generation_metadata.get("tokens_used", 0),
            confidence_score=confidence,
            query_analysis=query_analysis
        )
        
        return response
    
    # ============================================================================
    # MÉTHODES POUR FAD GENERATOR
    # ============================================================================
    
    def search_relevant_info(self, query: str, section_type: str = None, 
                           max_results: int = 3) -> List[Dict[str, Any]]:
        """
        Méthode pour le FAD Generator - Interface simplifiée
        
        Args:
            query: Contexte client ou terme de recherche
            section_type: Type de section FAD (ex: "Principales règles de gestion")
            max_results: Nombre maximum de résultats
        
        Returns:
            Liste de connaissances BC pertinentes
        """
        try:
            # Si on a un section_type, utiliser le FAD retriever
            if section_type:
                return self.fad_retriever.get_bc_knowledge_for_section(
                    section_type, query, max_results
                )
            
            # Sinon, recherche normale
            search_results = self.search_similar_chunks(query, top_k=max_results)
            
            # Convertir au bon format
            results = []
            for result in search_results:
                results.append({
                    "content": result.text,
                    "metadata": {
                        "page": min(result.pages) if result.pages else 0,
                        "page_start": min(result.pages) if result.pages else 0,
                        "page_end": max(result.pages) if result.pages else 0,
                        "section": result.section_title,
                        "business_area": result.business_area,
                        "similarity_score": result.similarity_score
                    },
                    "score": result.similarity_score
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Erreur dans search_relevant_info: {e}")
            return []
    
    def get_fad_recommendations(self, section_title: str, client_context: str, 
                              max_recommendations: int = 3) -> List[Dict[str, Any]]:
        """
        Obtient des recommandations BC pour une section FAD spécifique
        Version orientée consultant métier
        """
        try:
            # Obtenir les connaissances de base
            bc_knowledge = self.fad_retriever.get_bc_knowledge_for_section(
                section_title, client_context, max_recommendations * 2
            )
            
            if not bc_knowledge:
                return []
            
            # Transformer en recommandations consultant
            recommendations = []
            for knowledge in bc_knowledge[:max_recommendations]:
                rec_type = knowledge["metadata"].get("knowledge_type", "information")
                
                # Formater selon le type
                if rec_type == "procedure":
                    recommendation = self._format_procedure_recommendation(knowledge, section_title)
                elif rec_type == "configuration":
                    recommendation = self._format_configuration_recommendation(knowledge, section_title)
                elif rec_type == "best_practice":
                    recommendation = self._format_best_practice_recommendation(knowledge, section_title)
                elif rec_type == "warning":
                    recommendation = self._format_warning_recommendation(knowledge, section_title)
                else:
                    recommendation = self._format_general_recommendation(knowledge, section_title)
                
                recommendations.append(recommendation)
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Erreur dans get_fad_recommendations: {e}")
            return []
    
    def _format_procedure_recommendation(self, knowledge: Dict, section_title: str) -> Dict:
        """Formate une recommandation de procédure"""
        page = knowledge["metadata"].get("page", 0)
        
        return {
            "type": "procedure",
            "title": f"Procédure BC recommandée (page {page})",
            "content": knowledge["content"],
            "action_items": [
                "Configurer selon les étapes documentées",
                "Adapter aux besoins spécifiques du client",
                "Documenter les paramètres choisis"
            ],
            "business_value": "Standardisation et réduction des erreurs",
            "implementation_effort": "Moyen",
            "priority": "Haute",
            "metadata": knowledge["metadata"]
        }
    
    def _format_configuration_recommendation(self, knowledge: Dict, section_title: str) -> Dict:
        """Formate une recommandation de configuration"""
        page = knowledge["metadata"].get("page", 0)
        
        return {
            "type": "configuration",
            "title": f"Configuration BC (page {page})",
            "content": knowledge["content"],
            "action_items": [
                "Paramétrer les valeurs recommandées",
                "Tester en environnement de test d'abord",
                "Documenter les choix de configuration"
            ],
            "business_value": "Optimisation des performances et conformité",
            "implementation_effort": "Faible à moyen",
            "priority": "Moyenne",
            "metadata": knowledge["metadata"]
        }
    
    def _format_best_practice_recommendation(self, knowledge: Dict, section_title: str) -> Dict:
        """Formate une recommandation de best practice"""
        page = knowledge["metadata"].get("page", 0)
        
        return {
            "type": "best_practice",
            "title": f"Best practice Microsoft (page {page})",
            "content": knowledge["content"],
            "action_items": [
                "Implémenter selon les guidelines",
                "Former les utilisateurs concernés",
                "Mesurer l'impact après implémentation"
            ],
            "business_value": "Réduction des risques, amélioration de l'efficacité",
            "implementation_effort": "Variable",
            "priority": "Haute",
            "metadata": knowledge["metadata"]
        }
    
    def _format_warning_recommendation(self, knowledge: Dict, section_title: str) -> Dict:
        """Formate une recommandation d'avertissement"""
        page = knowledge["metadata"].get("page", 0)
        
        return {
            "type": "warning",
            "title": f"Point d'attention critique (page {page})",
            "content": knowledge["content"],
            "action_items": [
                "Évaluer l'impact sur le projet",
                "Prévoir des solutions de contournement",
                "Informer toutes les parties prenantes"
            ],
            "business_value": "Éviter les erreurs coûteuses, gérer les risques",
            "implementation_effort": "N/A - Prévention",
            "priority": "Critique",
            "metadata": knowledge["metadata"]
        }
    
    def _format_general_recommendation(self, knowledge: Dict, section_title: str) -> Dict:
        """Formate une recommandation générale"""
        page = knowledge["metadata"].get("page", 0)
        
        return {
            "type": "information",
            "title": f"Référence BC (page {page})",
            "content": knowledge["content"],
            "action_items": [
                "Consulter la documentation complète",
                "Adapter aux besoins du projet",
                "Documenter les décisions"
            ],
            "business_value": "Base de connaissances pour les décisions",
            "implementation_effort": "N/A",
            "priority": "Basse",
            "metadata": knowledge["metadata"]
        }
    
    def interactive_session(self):
        """Lance une session interactive avec le système RAG intelligent"""
        if self.vector_index is None:
            print("❌ Erreur: Aucun index vectoriel chargé.")
            print("Exécutez d'abord: python src/vector_indexer.py")
            return
        
        if self.groq_client is None:
            print("❌ Erreur: Client Groq non initialisé.")
            print("Vérifiez votre clé API GROQ_API_KEY")
            return
        
        print("\n" + "=" * 80)
        print("🤖 SYSTÈME RAG BUSINESS CENTRAL INTELLIGENT")
        print("=" * 80)
        print("Ce système comprend l'intention de vos questions")
        print("et trouve les informations pertinentes dans 8000+ pages de documentation.")
        print("\nCommandes:")
        print("  - Tapez votre question normalement")
        print("  - 'stats' : voir les statistiques")
        print("  - 'clear' : effacer l'écran")
        print("  - 'quit' ou 'exit' : quitter")
        print("=" * 80)
        
        while True:
            try:
                question = input("\n❓ Votre question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Session terminée. Au revoir!")
                    break
                
                if question.lower() == 'stats':
                    self.print_statistics()
                    continue
                
                if question.lower() == 'clear':
                    os.system('cls' if os.name == 'nt' else 'clear')
                    continue
                
                if not question:
                    continue
                
                # Poser la question
                response = self.ask_question(question, verbose=True)
                
                # Afficher la réponse
                response.pretty_print()
                
            except KeyboardInterrupt:
                print("\n\n👋 Session interrompue. Au revoir!")
                break
            except Exception as e:
                print(f"\n❌ Erreur: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
    
    def print_statistics(self):
        """Affiche les statistiques détaillées du système"""
        print("\n" + "=" * 80)
        print("📊 STATISTISTIQUES DÉTAILLÉES DU SYSTÈME RAG")
        print("=" * 80)
        print(f"Total de questions traitées: {self.stats['total_queries']}")
        print(f"Recherches réussies: {self.stats['successful_retrievals']}")
        print(f"Recherches sans résultat: {self.stats['failed_retrievals']}")
        success_rate = (self.stats['successful_retrievals']/self.stats['total_queries']*100 
                       if self.stats['total_queries'] > 0 else 0)
        print(f"Taux de succès: {success_rate:.1f}%")
        print(f"Temps moyen de génération: {self.stats['avg_generation_time']:.2f}s")
        print(f"Sources moyennes par question: {self.stats['avg_sources_per_query']:.1f}")
        print(f"Cache hits: {self.stats['cache_hits']}")
        
        if self.vector_index is not None:
            if isinstance(self.vector_index, faiss.Index):
                print(f"Vecteurs dans l'index: {self.vector_index.ntotal:,}")
            elif hasattr(self, 'chroma_collection'):
                print(f"Documents dans ChromaDB: {self.chroma_collection.count():,}")
        
        if self.chunks_metadata:
            # Distribution des domaines
            from collections import Counter
            domains = Counter([chunk.get("business_area", "unknown") 
                              for chunk in self.chunks_metadata])
            print(f"\n🏷️ DISTRIBUTION DES DOMAINES DANS L'INDEX:")
            for domain, count in domains.most_common(5):
                percentage = (count / len(self.chunks_metadata)) * 100
                print(f"  {domain}: {count:,} ({percentage:.1f}%)")
        
        print("=" * 80)


# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale pour tester le système RAG intelligent"""
    import sys
    
    print("🚀 Initialisation du système RAG Business Central intelligent...")
    
    # Initialiser le système
    try:
        rag_system = BusinessCentralRAGSystem()
    except Exception as e:
        print(f"❌ Erreur lors de l'initialisation: {e}")
        return
    
    # Charger l'index vectoriel
    vector_db_path = "data/vector_db"
    
    if not os.path.exists(vector_db_path):
        print(f"❌ Répertoire vector_db non trouvé: {vector_db_path}")
        print("Exécutez d'abord: python src/vector_indexer.py")
        return
    
    try:
        rag_system.load_vector_index(vector_db_path)
    except Exception as e:
        print(f"❌ Erreur lors du chargement de l'index: {e}")
        return
    
    # Vérifier Groq
    if rag_system.groq_client is None:
        print("⚠️  Attention: Client Groq non initialisé")
        print("Pour utiliser la génération, définissez GROQ_API_KEY")
        print("export GROQ_API_KEY='votre-cle-api'")
        print("Ou ajoutez-la à un fichier .env")
        test_mode = True
    else:
        test_mode = False
    
    # Mode d'exécution
    if len(sys.argv) > 1:
        # Mode question unique
        question = " ".join(sys.argv[1:])
        print(f"\n❓ Question: {question}")
        
        if test_mode:
            # Mode test sans Groq
            search_results = rag_system.search_similar_chunks(question)
            print(f"\n🔍 {len(search_results)} source(s) trouvée(s):")
            for i, result in enumerate(search_results[:5]):
                pages_str = f"{result.pages[0]}" if len(result.pages) == 1 else f"{result.pages[0]}-{result.pages[-1]}"
                print(f"\n{i+1}. Pages {pages_str} | {result.section_title}")
                print(f"   Domaine: {result.business_area} | Similarité: {result.similarity_score:.3f}")
                print(f"   Extrait: {result.text[:200]}...")
        else:
            # Mode complet avec Groq
            response = rag_system.ask_question(question)
            response.pretty_print()
    
    else:
        # Mode interactif
        if test_mode:
            print("\n🔍 MODE TEST - Recherche vectorielle seulement")
            print("Le système analysera votre question et trouvera les sources pertinentes")
            print("Tapez 'quit' pour quitter")
            print("=" * 80)
            
            while True:
                try:
                    question = input("\n❓ Question (test): ").strip()
                    
                    if question.lower() in ['quit', 'exit', 'q']:
                        break
                    
                    # Analyser la question
                    query_analysis = QueryEnhancer.enhance_query(question)
                    print(f"\n🔍 ANALYSE:")
                    print(f"   Intentions: {', '.join(query_analysis['detected_intents']) or 'Aucune'}")
                    print(f"   Domaine: {query_analysis['business_area']}")
                    if query_analysis['keywords']:
                        print(f"   Mots-clés: {', '.join(query_analysis['keywords'][:5])}")
                    
                    # Rechercher
                    search_results = rag_system.search_similar_chunks(question)
                    print(f"\n🔍 {len(search_results)} SOURCE(S) TROUVÉE(S):")
                    
                    for i, result in enumerate(search_results[:5]):
                        pages_str = f"{result.pages[0]}" if len(result.pages) == 1 else f"{result.pages[0]}-{result.pages[-1]}"
                        print(f"\n{i+1}. Pages {pages_str} | {result.section_title}")
                        print(f"   Domaine: {result.business_area} | Similarité: {result.similarity_score:.3f}")
                        print(f"   Extrait: {result.text[:200]}...")
                        
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"❌ Erreur: {e}")
        else:
            # Session interactive complète
            rag_system.interactive_session()
    
    # Afficher les statistiques finales
    rag_system.print_statistics()


if __name__ == "__main__":
    main()