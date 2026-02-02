"""
Optimiseur final pour améliorer la cohérence et réduire la longueur
"""
import re
from typing import List, Tuple, Dict, Any
from collections import Counter


class DocumentOptimizer:
    """Optimise le document final pour cohérence et concision"""
    
    def __init__(self):
        self.optimization_rules = [
            self.remove_redundant_phrases,
            self.merge_similar_sentences,
            self.shorten_long_sentences,
            self.standardize_terminology,
            self.add_cross_references,
            self.ensure_consistent_style
        ]
    
    def optimize_document(self, sections: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
        """Optimise toutes les sections du document"""
        optimized_sections = []
        
        # 1. Analyse globale
        document_analysis = self.analyze_document(sections)
        
        # 2. Optimisation section par section
        for section_id, title, content in sections:
            optimized_content = content
            
            # Appliquer toutes les règles d'optimisation
            for rule in self.optimization_rules:
                optimized_content = rule(optimized_content, section_id, document_analysis)
            
            # Limiter la longueur
            optimized_content = self.limit_section_length(optimized_content, 250)
            
            optimized_sections.append((section_id, title, optimized_content))
        
        # 3. Optimisation globale
        optimized_sections = self.global_optimization(optimized_sections)
        
        return optimized_sections
    
    def analyze_document(self, sections: List[Tuple[str, str, str]]) -> Dict[str, Any]:
        """Analyse le document pour identifier les patterns"""
        all_text = " ".join([content for _, _, content in sections])
        
        # Compter les mots
        words = re.findall(r'\b\w+\b', all_text.lower())
        word_freq = Counter(words)
        
        # Identifier les phrases répétitives
        sentences = []
        for _, _, content in sections:
            sentences.extend(re.split(r'[.!?]+', content))
        
        # Phrases communes
        sentence_freq = Counter([s.strip().lower() for s in sentences if len(s.split()) > 3])
        
        # Concepts par section
        concepts_by_section = {}
        for section_id, title, content in sections:
            concepts = self.extract_concepts(content)
            concepts_by_section[section_id] = {
                "title": title,
                "concepts": concepts,
                "word_count": len(content.split())
            }
        
        return {
            "total_words": len(words),
            "total_sections": len(sections),
            "common_words": [w for w, c in word_freq.most_common(20) if c > 2],
            "repeated_sentences": [s for s, c in sentence_freq.most_common(10) if c > 1],
            "concepts_by_section": concepts_by_section,
            "avg_words_per_section": len(words) / len(sections) if sections else 0
        }
    
    def extract_concepts(self, text: str) -> List[str]:
        """Extrait les concepts d'un texte"""
        # Groupes nominaux de 2-4 mots
        pattern = r'\b(?:\w+\s+){1,3}\w+\b'
        candidates = re.findall(pattern, text)
        
        # Filtrer les groupes intéressants
        concepts = []
        for candidate in candidates:
            words = candidate.lower().split()
            # Éviter les phrases trop courtes ou trop longues
            if 2 <= len(words) <= 4:
                # Vérifier si c'est un concept métier
                business_terms = {
                    'workflow', 'approbation', 'validation', 'configuration',
                    'document', 'rapport', 'interface', 'intégration',
                    'volume', 'performance', 'optimisation', 'solution'
                }
                if any(term in candidate.lower() for term in business_terms):
                    concepts.append(candidate)
        
        return list(set(concepts))[:10]
    
    def remove_redundant_phrases(self, content: str, section_id: str, 
                               analysis: Dict) -> str:
        """Supprime les phrases redondantes"""
        sentences = re.split(r'[.!?]+', content)
        unique_sentences = []
        seen_sentences = set()
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Normaliser pour comparaison
            normalized = self.normalize_sentence(sentence)
            
            if normalized not in seen_sentences:
                seen_sentences.add(normalized)
                unique_sentences.append(sentence)
            else:
                # Phrase déjà vue - vérifier si c'est important
                if self.is_critical_sentence(sentence):
                    # Garder mais marquer comme répétition
                    unique_sentences.append(f"{sentence} (mentionné précédemment)")
        
        return '. '.join(unique_sentences) + '.'
    
    def normalize_sentence(self, sentence: str) -> str:
        """Normalise une phrase pour la comparaison"""
        # Enlever la ponctuation, mettre en minuscule
        normalized = re.sub(r'[^\w\s]', '', sentence.lower())
        
        # Supprimer les mots vides
        stop_words = {
            'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 'ou',
            'à', 'au', 'aux', 'dans', 'sur', 'pour', 'par', 'avec', 'est',
            'sont', 'a', 'ont', 'ce', 'cet', 'cette', 'ces'
        }
        
        words = [w for w in normalized.split() 
                if w not in stop_words and len(w) > 2]
        
        # Trier pour l'ordre indépendant
        return ' '.join(sorted(set(words)))
    
    def is_critical_sentence(self, sentence: str) -> bool:
        """Détermine si une phrase est critique (doit être gardée)"""
        critical_indicators = [
            'doit', 'obligatoire', 'nécessaire', 'requis', 'essentiel',
            'critique', 'important', 'vital', 'fondamental', 'indispensable'
        ]
        
        sentence_lower = sentence.lower()
        return any(indicator in sentence_lower for indicator in critical_indicators)
    
    def merge_similar_sentences(self, content: str, section_id: str,
                              analysis: Dict) -> str:
        """Fusionne les phrases similaires"""
        sentences = re.split(r'[.!?]+', content)
        if len(sentences) <= 1:
            return content
        
        merged_sentences = []
        i = 0
        
        while i < len(sentences):
            current = sentences[i].strip()
            if not current:
                i += 1
                continue
            
            if i + 1 < len(sentences):
                next_sent = sentences[i + 1].strip()
                if next_sent and self.are_similar(current, next_sent):
                    # Fusionner
                    merged = self.merge_two_sentences(current, next_sent)
                    merged_sentences.append(merged)
                    i += 2  # Sauter les deux
                else:
                    merged_sentences.append(current)
                    i += 1
            else:
                merged_sentences.append(current)
                i += 1
        
        return '. '.join(merged_sentences) + '.'
    
    def are_similar(self, sent1: str, sent2: str, threshold: float = 0.6) -> bool:
        """Détermine si deux phrases sont similaires"""
        # Méthode simple basée sur les mots communs
        words1 = set(sent1.lower().split())
        words2 = set(sent2.lower().split())
        
        if not words1 or not words2:
            return False
        
        common = words1.intersection(words2)
        similarity = len(common) / min(len(words1), len(words2))
        
        return similarity >= threshold
    
    def merge_two_sentences(self, sent1: str, sent2: str) -> str:
        """Fusionne deux phrases similaires"""
        # Garder la plus longue ou combiner
        if len(sent1) > len(sent2):
            base = sent1
            addition = sent2
        else:
            base = sent2
            addition = sent1
        
        # Éviter la répétition
        words_base = set(base.lower().split())
        words_addition = addition.lower().split()
        
        # Garder seulement les mots nouveaux
        new_words = [w for w in words_addition if w not in words_base]
        
        if new_words:
            combined = f"{base} {' '.join(new_words)}"
        else:
            combined = base
        
        return combined.strip()
    
    def shorten_long_sentences(self, content: str, section_id: str,
                             analysis: Dict) -> str:
        """Raccourcit les phrases trop longues"""
        sentences = re.split(r'[.!?]+', content)
        shortened_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            words = sentence.split()
            if len(words) > 25:  # Phrase trop longue
                # Diviser en deux
                midpoint = len(words) // 2
                part1 = ' '.join(words[:midpoint])
                part2 = ' '.join(words[midpoint:])
                shortened = f"{part1}. {part2}"
                shortened_sentences.append(shortened)
            else:
                shortened_sentences.append(sentence)
        
        return '. '.join(shortened_sentences) + '.'
    
    def standardize_terminology(self, content: str, section_id: str,
                              analysis: Dict) -> str:
        """Standardise la terminologie"""
        # Mapping de termes
        terminology_map = {
            r'\bwork ?flow\b': 'workflow',
            r'\bKPI\b': 'KPI',
            r'\bB\.?C\.?\b': 'Business Central',
            r'\bDynamics\s+365\b': 'Dynamics 365',
            r'\bparamétrage\b': 'paramétrage',
            r'\bconfig\b': 'configuration',
        }
        
        standardized = content
        for pattern, replacement in terminology_map.items():
            standardized = re.sub(pattern, replacement, standardized, flags=re.IGNORECASE)
        
        return standardized
    
    def add_cross_references(self, content: str, section_id: str,
                           analysis: Dict) -> str:
        """Ajoute des références croisées intelligentes"""
        # Pour l'instant, version simple
        # Dans une version avancée, on analyserait les concepts
        # et on ajouterait des références aux autres sections
        
        return content
    
    def ensure_consistent_style(self, content: str, section_id: str,
                              analysis: Dict) -> str:
        """Assure un style cohérent"""
        # Capitaliser les débuts de phrases
        sentences = re.split(r'[.!?]+', content)
        capitalized = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                # Capitaliser la première lettre
                if sentence and sentence[0].islower():
                    sentence = sentence[0].upper() + sentence[1:]
                capitalized.append(sentence)
        
        return '. '.join(capitalized) + '.'
    
    def limit_section_length(self, content: str, max_words: int = 250) -> str:
        """Limite la longueur d'une section"""
        words = content.split()
        
        if len(words) <= max_words:
            return content
        
        # Trouver une coupure naturelle
        truncated = ' '.join(words[:max_words])
        
        # Chercher le dernier point
        last_period = truncated.rfind('. ')
        if last_period > max_words * 0.7:  # Si on a un point pas trop loin
            truncated = truncated[:last_period + 1]
        
        truncated += "\n[... section tronquée pour concision ...]"
        
        return truncated
    
    def global_optimization(self, sections: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
        """Optimisation globale du document"""
        # 1. Équilibrer les longueurs
        word_counts = [len(content.split()) for _, _, content in sections]
        avg_words = sum(word_counts) / len(word_counts) if word_counts else 0
        
        optimized = []
        for section_id, title, content in sections:
            current_words = len(content.split())
            
            if current_words > avg_words * 1.5:
                # Trop long - réduire
                target = int(avg_words * 1.2)
                content = self.limit_section_length(content, target)
            
            optimized.append((section_id, title, content))
        
        # 2. Vérifier la progression logique
        return optimized


# Singleton global
document_optimizer = DocumentOptimizer()