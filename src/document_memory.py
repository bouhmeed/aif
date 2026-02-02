"""
Système de mémoire intelligente pour coordination inter-sections
"""
import re
import json
from typing import Dict, List, Set, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib


@dataclass
class ConceptEntry:
    """Stocke un concept métier et où il a été mentionné"""
    concept: str
    normalized_form: str
    first_mention: str  # "2.1" pour section 2.1
    all_mentions: List[str] = field(default_factory=list)
    summary: str = ""
    category: str = ""  # "business_rule", "document", "kpi", "issue", "solution"
    importance: float = 0.5  # 0.0 à 1.0


@dataclass
class SectionSummary:
    """Résumé d'une section générée"""
    section_id: str
    title: str
    key_concepts: List[str]
    main_points: List[str]
    word_count: int
    generated_content: str


class DocumentMemory:
    """Mémoire intelligente pour coordination du document entier"""
    
    def __init__(self):
        # Concepts mentionnés dans tout le document
        self.concepts: Dict[str, ConceptEntry] = {}
        
        # Résumés de chaque section
        self.sections: Dict[str, SectionSummary] = {}
        
        # Structure du document
        self.document_structure = {
            "client_needs": [],
            "bc_solutions": [],
            "critical_issues": [],
            "recommendations": [],
            "assumptions": []
        }
        
        # Pour détection de similarité
        self.content_hashes: Set[str] = set()
        
        # Ordre de génération
        self.generation_order: List[str] = []
        
        # Statistiques
        self.stats = {
            "total_concepts": 0,
            "redundancy_prevented": 0,
            "cross_references_added": 0
        }
    
    def register_section(self, section_id: str, title: str, content: str):
        """Enregistre une section générée dans la mémoire"""
        
        # Extraire les concepts clés
        key_concepts = self._extract_key_concepts(content)
        main_points = self._extract_main_points(content)
        
        # Créer le résumé
        summary = SectionSummary(
            section_id=section_id,
            title=title,
            key_concepts=key_concepts,
            main_points=main_points,
            word_count=len(content.split()),
            generated_content=content
        )
        
        # Enregistrer
        self.sections[section_id] = summary
        self.generation_order.append(section_id)
        
        # Enregistrer les concepts
        for concept in key_concepts:
            self._register_concept(concept, section_id, content)
        
        # Mettre à jour la structure du document
        self._update_document_structure(content, section_id)
        
        return summary
    
    def _extract_key_concepts(self, text: str, max_concepts: int = 8) -> List[str]:
        """Extrait les concepts métiers clés d'un texte"""
        # Mots clés Business Central
        bc_keywords = {
            "workflow", "approbation", "validation", "règle", "procédure",
            "document", "rapport", "kpi", "indicateur", "tableau de bord",
            "configuration", "paramètre", "interface", "intégration", "api",
            "volume", "performance", "optimisation", "scalabilité", "migration",
            "client", "fournisseur", "article", "stock", "inventaire",
            "facture", "devis", "commande", "paiement", "budget", "projet"
        }
        
        # Phrases importantes (contiennent des mots clés)
        sentences = re.split(r'[.!?]+', text)
        concepts = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            # Vérifier si la phrase contient des mots clés importants
            keywords_found = [kw for kw in bc_keywords if kw in sentence_lower]
            
            if keywords_found:
                # Prendre le cœur de la phrase (8-12 mots)
                words = sentence.split()
                if len(words) > 12:
                    # Prendre la partie centrale
                    start = max(0, len(words)//2 - 6)
                    core = " ".join(words[start:start+12])
                    concepts.append(core.strip())
                else:
                    concepts.append(sentence.strip())
        
        # Limiter et dédupliquer
        unique_concepts = []
        seen = set()
        for concept in concepts:
            concept_hash = hashlib.md5(concept.lower().encode()).hexdigest()[:8]
            if concept_hash not in seen:
                seen.add(concept_hash)
                unique_concepts.append(concept)
        
        return unique_concepts[:max_concepts]
    
    def _extract_main_points(self, text: str) -> List[str]:
        """Extrait les points principaux (phrases importantes)"""
        # Split par phrases
        sentences = re.split(r'[.!?]+', text)
        
        # Filtrer les phrases significatives (longueur, contenu)
        important_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence.split()) >= 5 and len(sentence.split()) <= 25:
                # Vérifier si c'est un point important
                if any(marker in sentence.lower() for marker in [
                    'doit', 'nécessite', 'recommandé', 'important', 'critique',
                    'besoin', 'exige', 'oblige', 'requiert', 'essentiel'
                ]):
                    important_sentences.append(sentence)
        
        return important_sentences[:5]
    
    def _register_concept(self, concept: str, section_id: str, context: str):
        """Enregistre un concept dans la mémoire globale"""
        
        # Normaliser le concept
        normalized = self._normalize_concept(concept)
        
        if normalized in self.concepts:
            # Concept déjà mentionné - mettre à jour
            entry = self.concepts[normalized]
            entry.all_mentions.append(section_id)
            
            # Mettre à jour le résumé si besoin
            if len(context) > len(entry.summary):
                entry.summary = context[:200] + "..."
        else:
            # Nouveau concept
            category = self._categorize_concept(concept)
            importance = self._calculate_importance(concept, context)
            
            entry = ConceptEntry(
                concept=concept,
                normalized_form=normalized,
                first_mention=section_id,
                all_mentions=[section_id],
                summary=context[:200] + "...",
                category=category,
                importance=importance
            )
            
            self.concepts[normalized] = entry
            self.stats["total_concepts"] += 1
    
    def _normalize_concept(self, concept: str) -> str:
        """Normalise un concept pour la comparaison"""
        # Supprimer la ponctuation, mettre en minuscule
        normalized = re.sub(r'[^\w\s]', '', concept.lower())
        
        # Supprimer les mots vides
        stop_words = {'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 'ou'}
        words = [w for w in normalized.split() if w not in stop_words and len(w) > 2]
        
        # Trier les mots pour l'ordre indépendant
        return ' '.join(sorted(set(words)))
    
    def _categorize_concept(self, concept: str) -> str:
        """Catégorise un concept"""
        concept_lower = concept.lower()
        
        categories = {
            "business_rule": ["règle", "doit", "oblige", "interdit", "validation"],
            "document": ["document", "rapport", "fiche", "état", "formulaire"],
            "kpi": ["kpi", "indicateur", "métrique", "statistique", "performance"],
            "issue": ["problème", "erreur", "bloque", "manque", "limitation"],
            "solution": ["solution", "configurer", "paramétrer", "implémenter"],
            "process": ["workflow", "processus", "procédure", "étape", "flux"],
            "data": ["volume", "donnée", "information", "base", "stockage"],
            "integration": ["interface", "api", "intégration", "connecteur"]
        }
        
        for category, keywords in categories.items():
            if any(keyword in concept_lower for keyword in keywords):
                return category
        
        return "general"
    
    def _calculate_importance(self, concept: str, context: str) -> float:
        """Calcule l'importance d'un concept"""
        importance = 0.5  # Base
        
        # Bonus pour longueur
        if len(concept.split()) >= 4:
            importance += 0.1
        
        # Bonus pour position dans la phrase
        sentences = context.split('. ')
        for sentence in sentences:
            if concept in sentence:
                words = sentence.split()
                if len(words) <= 3:  # Titre ou début
                    importance += 0.2
        
        # Bonus pour mots d'importance
        important_words = ["critique", "essentiel", "obligatoire", "nécessite", "doit"]
        if any(word in concept.lower() for word in important_words):
            importance += 0.3
        
        return min(1.0, importance)
    
    def _update_document_structure(self, content: str, section_id: str):
        """Met à jour la structure globale du document"""
        content_lower = content.lower()
        
        # Détecter les besoins client
        need_patterns = ["client a besoin", "besoin de", "nécessite", "requiert"]
        if any(pattern in content_lower for pattern in need_patterns):
            self.document_structure["client_needs"].append(section_id)
        
        # Détecter les solutions BC
        solution_patterns = ["solution bc", "business central", "configurer", "paramétrer"]
        if any(pattern in content_lower for pattern in solution_patterns):
            self.document_structure["bc_solutions"].append(section_id)
    
    def should_repeat_concept(self, concept: str, current_section: str) -> Dict[str, Any]:
        """
        Détermine si un concept doit être répété ou référencé
        
        Retourne un dict avec:
        - "action": "mention", "reference", "skip"
        - "reference_to": section_id à référencer
        - "message": message à inclure
        """
        normalized = self._normalize_concept(concept)
        
        if normalized not in self.concepts:
            # Concept jamais vu
            return {
                "action": "mention",
                "reference_to": None,
                "message": concept
            }
        
        entry = self.concepts[normalized]
        
        # Vérifier si c'est la même section
        if current_section in entry.all_mentions:
            # Déjà dans cette section - probablement OK (développement)
            return {
                "action": "mention",
                "reference_to": None,
                "message": concept
            }
        
        # Concept déjà vu dans d'autres sections
        self.stats["redundancy_prevented"] += 1
        
        # Si haute importance, on peut répéter avec référence
        if entry.importance >= 0.8:
            return {
                "action": "reference",
                "reference_to": entry.first_mention,
                "message": f"Concernant {concept} (déjà abordé en section {entry.first_mention})"
            }
        else:
            # Basse importance - juste référencer
            return {
                "action": "reference_light",
                "reference_to": entry.first_mention,
                "message": f"(cf. section {entry.first_mention})"
            }
    
    def get_context_for_section(self, section_id: str, section_title: str) -> Dict[str, Any]:
        """
        Retourne le contexte pertinent pour une nouvelle section
        """
        # Ce qui a déjà été généré
        previous_sections = [
            s for s in self.generation_order 
            if self._should_be_referenced(s, section_id)
        ]
        
        # Concepts importants déjà mentionnés
        important_concepts = [
            entry for entry in self.concepts.values()
            if entry.importance >= 0.7 and section_id not in entry.all_mentions
        ]
        
        # Résumés des sections précédentes pertinentes
        relevant_summaries = []
        for sec_id in previous_sections[-3:]:  # 3 dernières max
            if sec_id in self.sections:
                summary = self.sections[sec_id]
                relevant_summaries.append({
                    "id": summary.section_id,
                    "title": summary.title,
                    "key_points": summary.main_points[:2]
                })
        
        return {
            "already_generated": len(self.sections),
            "previous_sections": previous_sections,
            "important_concepts": [
                {
                    "concept": entry.concept,
                    "first_mention": entry.first_mention,
                    "importance": entry.importance
                }
                for entry in important_concepts[:5]
            ],
            "relevant_summaries": relevant_summaries,
            "document_structure": {
                "client_needs": self.document_structure["client_needs"][-3:],
                "bc_solutions": self.document_structure["bc_solutions"][-3:]
            }
        }
    
    def _should_be_referenced(self, other_section: str, current_section: str) -> bool:
        """Détermine si une section devrait être référencée"""
        # Ne pas se référencer soi-même
        if other_section == current_section:
            return False
        
        # Extraire les numéros de section
        try:
            other_num = float(other_section.replace('.', '', 1))
            current_num = float(current_section.replace('.', '', 1))
            
            # Référencer seulement les sections précédentes
            return other_num < current_num
        except:
            return True
    
    def generate_global_summary(self) -> str:
        """Génère un résumé global du document"""
        summary_parts = []
        
        summary_parts.append("📋 RÉSUMÉ GLOBAL DU DOCUMENT")
        summary_parts.append("=" * 50)
        
        # Concepts les plus importants
        top_concepts = sorted(
            self.concepts.values(),
            key=lambda x: x.importance,
            reverse=True
        )[:5]
        
        if top_concepts:
            summary_parts.append("\n🔑 CONCEPTS CLÉS :")
            for concept in top_concepts:
                summary_parts.append(f"  • {concept.concept} (section {concept.first_mention})")
        
        # Structure du document
        summary_parts.append("\n🏗️ STRUCTURE :")
        summary_parts.append(f"  • Besoins client: {len(self.document_structure['client_needs'])} sections")
        summary_parts.append(f"  • Solutions BC: {len(self.document_structure['bc_solutions'])} sections")
        summary_parts.append(f"  • Total sections: {len(self.sections)}")
        
        # Statistiques
        summary_parts.append("\n📊 STATISTIQUES :")
        summary_parts.append(f"  • Concepts uniques: {self.stats['total_concepts']}")
        summary_parts.append(f"  • Répétitions évitées: {self.stats['redundancy_prevented']}")
        summary_parts.append(f"  • Références ajoutées: {self.stats['cross_references_added']}")
        
        return "\n".join(summary_parts)
    
    def to_dict(self) -> Dict:
        """Sérialise la mémoire pour debug/analyse"""
        return {
            "concepts": {
                norm: {
                    "concept": entry.concept,
                    "mentions": entry.all_mentions,
                    "category": entry.category,
                    "importance": entry.importance
                }
                for norm, entry in self.concepts.items()
            },
            "sections": {
                sec_id: {
                    "title": summary.title,
                    "concepts": summary.key_concepts,
                    "word_count": summary.word_count
                }
                for sec_id, summary in self.sections.items()
            },
            "stats": self.stats,
            "generation_order": self.generation_order
        }


# Singleton pour mémoire globale
global_memory = DocumentMemory()