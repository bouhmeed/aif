"""
Générateur de sections avec mémoire et coordination intelligente - VERSION CORRIGÉE
"""
import os
import re
from typing import Dict, List, Any, Optional, Tuple
from langchain_groq import ChatGroq
from dotenv import load_dotenv

from .document_memory import DocumentMemory, global_memory

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


class CoordinatedSectionGenerator:
    """Génère des sections coordonnées avec mémoire globale - Version corrigée"""
    
    def __init__(self):
        self.memory = global_memory
        self.llm = None
        
        if GROQ_API_KEY:
            self.llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=0.3,
                groq_api_key=GROQ_API_KEY
            )
    
    def generate_with_memory(self, process_title: str, section_id: str, 
                           section_title: str, instruction: str, 
                           all_text: str, use_rag: bool = True) -> str:
        """
        Génère une section avec prise en compte de la mémoire globale
        Version corrigée pour un style plus naturel
        """
        # 1. Obtenir le contexte global
        global_context = self.memory.get_context_for_section(section_id, section_title)
        
        # 2. Préparer le contexte spécifique
        specific_context = self._prepare_specific_context(
            section_title, all_text, instruction
        )
        
        # 3. Construire le prompt intelligent (version corrigée)
        prompt = self._build_natural_prompt(
            process_title, section_id, section_title,
            instruction, specific_context, global_context
        )
        
        # 4. Générer avec LLM
        if self.llm:
            try:
                response = self.llm.invoke(prompt).content.strip()
                
                # 5. Nettoyer la réponse
                cleaned_response = self._clean_response(response, section_title)
                
                # 6. Coordonner avec la mémoire (version améliorée)
                coordinated_response = self._coordinate_naturally(
                    cleaned_response, section_id, section_title
                )
                
                # 7. Nettoyer les artefacts
                final_response = self._final_cleanup(coordinated_response)
                
                # 8. Enregistrer dans la mémoire
                self.memory.register_section(
                    section_id, section_title, final_response
                )
                
                return final_response
                
            except Exception as e:
                print(f"⚠️ Erreur génération coordonnée: {e}")
                return self._improved_fallback(section_title, specific_context)
        
        return self._improved_fallback(section_title, specific_context)
    
    def _prepare_specific_context(self, section_title: str, 
                                all_text: str, instruction: str) -> Dict[str, Any]:
        """Prépare le contexte spécifique à la section"""
        # Filtrer le texte par mots-clés de section
        section_keywords = self._get_section_keywords(section_title)
        
        if section_keywords and all_text.strip():
            lines = all_text.split('\n')
            filtered_lines = [
                line for line in lines
                if any(kw in line.lower() for kw in section_keywords) and line.strip()
            ]
            if filtered_lines:
                context_text = "\n".join(filtered_lines[:20]).strip()  # Limiter à 20 lignes
            else:
                # Prendre les premières lignes significatives
                lines = [line.strip() for line in all_text.split('\n') if line.strip()]
                context_text = "\n".join(lines[:15])
        else:
            # Prendre un extrait significatif
            lines = [line.strip() for line in all_text.split('\n') if line.strip()]
            context_text = "\n".join(lines[:15])
        
        return {
            "section_keywords": section_keywords,
            "filtered_text": context_text[:2000],  # Limiter la taille
            "instruction": instruction,
            "has_content": bool(all_text.strip())
        }
    
    def _get_section_keywords(self, section_title: str) -> List[str]:
        """Retourne les mots-clés pour une section"""
        keywords_map = {
            "Contexte et hypothèses": [
                "objectif", "besoin", "hypothèse", "situation", "problème",
                "client", "but", "finalité", "contexte", "background", 
                "enjeu", "défi", "challenge", "pain point", "douleur"
            ],
            "Principales règles de gestion": [
                "règle", "doit", "valide", "condition", "workflow",
                "contrôle", "exige", "oblige", "interdit", "validation",
                "approbation", "procédure", "politique", "standard"
            ],
            "Documents et statistiques": [
                "document", "rapport", "état", "KPI", "écran",
                "fiche", "journal", "tableau", "dashboard", "statistique",
                "métrique", "indicateur", "reporting", "suivi"
            ],
            "Volume des données": [
                "volume", "nombre", "fréquence", "transaction", "ligne",
                "par jour", "mensuel", "annuel", "pic", "charge",
                "performance", "optimisation", "scalabilité", "capacité"
            ],
            "Écarts critiques et interfaces": [
                "écart", "bloque", "manque", "interface", "API",
                "non pris en charge", "limitation", "risque", "incompatibilité",
                "intégration", "connecteur", "gap", "décalage"
            ]
        }
        
        return keywords_map.get(section_title, [])
    
    def _build_natural_prompt(self, process_title: str, section_id: str,
                            section_title: str, instruction: str,
                            specific_context: Dict, global_context: Dict) -> str:
        """Construit un prompt naturel avec coordination intelligente"""
        
        # Formater ce qui a déjà été couvert de manière concise
        already_covered = self._format_concise_context(global_context)
        
        # Instructions de coordination naturelles
        coordination_guidance = self._get_natural_guidance(section_title, global_context)
        
        # Style d'écriture
        writing_style = self._get_writing_style(section_title)
        
        prompt = f"""# RÔLE : CONSULTANT SENIOR BUSINESS CENTRAL

## 📋 CONTEXTE DU DOCUMENT :
**Processus :** {process_title}
**Section en cours :** {section_id}. {section_title}

{already_covered}

{coordination_guidance}

{writing_style}

## 📝 INSTRUCTIONS DU TEMPLATE :
{instruction or "Aucune instruction spécifique."}

## 🔍 INFORMATIONS CLIENT (EXTRAITS PERTINENTS) :
{specific_context['filtered_text'] or "Aucune information spécifique disponible."}

## 🎯 TON ANALYSE CONSULTANT :
"""
        
        return prompt
    
    def _format_concise_context(self, global_context: Dict) -> str:
        """Formate le contexte déjà couvert de manière concise"""
        if not global_context.get("relevant_summaries"):
            return "## 📌 C'EST LA PREMIÈRE SECTION DE CE DOCUMENT"
        
        parts = ["## 📌 CONTEXTE DES SECTIONS ANTÉRIEURES :"]
        
        for summary in global_context.get("relevant_summaries", [])[-2:]:  # 2 dernières seulement
            parts.append(f"\n**{summary['id']} - {summary['title']}**")
            if summary.get('key_points'):
                parts.append(f"Points clés : {', '.join(summary['key_points'][:2])}")
        
        # Concepts importants déjà abordés
        important_concepts = global_context.get("important_concepts", [])
        if important_concepts:
            concepts_list = ", ".join([c['concept'] for c in important_concepts[:3]])
            parts.append(f"\n**Concepts déjà traités :** {concepts_list}")
        
        parts.append("\n**CONSEIL :** Faire référence à ces éléments si pertinent, mais développer de nouveaux aspects.")
        
        return "\n".join(parts)
    
    def _get_natural_guidance(self, section_title: str, global_context: Dict) -> str:
        """Retourne des conseils de coordination naturels"""
        
        guidance = []
        
        # Directives générales
        guidance.append("## 🎯 DIRECTIVES DE RÉDACTION :")
        guidance.append("1. **Style naturel de consultant** : Écrire de manière fluide et professionnelle")
        guidance.append("2. **Éviter les répétitions** : Ne pas redire ce qui a déjà été couvert")
        guidance.append("3. **Références contextuelles** : Si tu dois mentionner un concept déjà abordé, utiliser des références naturelles comme 'comme mentionné précédemment' ou 'en complément de la section X'")
        guidance.append("4. **Valeur ajoutée** : Apporter de nouvelles perspectives et informations")
        guidance.append("5. **Structure claire** : Utiliser des paragraphes et des listes si nécessaire")
        
        # Conseils spécifiques par section
        section_guidance = {
            "Contexte et hypothèses": [
                "• Présenter une vue d'ensemble claire de la situation",
                "• Identifier les problèmes métiers principaux",
                "• Formuler des hypothèses réalistes et testables",
                "• Éviter les détails techniques (garder pour les sections suivantes)"
            ],
            "Principales règles de gestion": [
                "• Décrire des règles actionnables et spécifiques",
                "• Mentionner les configurations Business Central nécessaires",
                "• Préciser les validations et contrôles requis",
                "• Si une règle est liée à un besoin mentionné précédemment, faire le lien naturellement"
            ],
            "Documents et statistiques": [
                "• Proposer des documents et KPIs pertinents pour le contexte",
                "• Associer chaque métrique à un objectif business",
                "• Mentionner les outils de reporting disponibles dans BC",
                "• Ne pas répéter les règles établies dans d'autres sections"
            ],
            "Volume des données": [
                "• Donner des estimations réalistes basées sur le contexte",
                "• Analyser l'impact sur les performances système",
                "• Proposer des stratégies d'optimisation concrètes",
                "• Inclure des recommandations pratiques"
            ],
            "Écarts critiques et interfaces": [
                "• Identifier les écarts spécifiques non encore mentionnés",
                "• Proposer des solutions Business Central adaptées",
                "• Prioriser par impact sur le business",
                "• Inclure un plan d'action réaliste"
            ]
        }
        
        if section_title in section_guidance:
            guidance.append(f"\n## 💡 CONSEILS SPÉCIFIQUES POUR '{section_title}' :")
            guidance.extend(section_guidance[section_title])
        
        return "\n".join(guidance)
    
    def _get_writing_style(self, section_title: str) -> str:
        """Définit le style d'écriture pour la section"""
        
        styles = {
            "Contexte et hypothèses": """
## ✍️ STYLE POUR CETTE SECTION :
• **Ton** : Analytique mais accessible
• **Longueur** : 2-3 paragraphes maximum
• **Structure** : Situation → Problèmes → Objectifs → Hypothèses
• **Éviter** : Les listes pointées, les détails techniques
• **Privilégier** : Des paragraphes narratifs fluides
""",
            "Principales règles de gestion": """
## ✍️ STYLE POUR CETTE SECTION :
• **Ton** : Précis et actionnable
• **Structure** : Une règle par paragraphe ou section courte
• **Format** : Règle métier → Implémentation BC → Contrôles → Bénéfices
• **Utiliser** : Des listes à puces pour les points techniques si nécessaire
""",
            "Documents et statistiques": """
## ✍️ STYLE POUR CETTE SECTION :
• **Ton** : Pratique et orienté résultats
• **Structure** : Documents → KPIs → Outils → Indicateurs
• **Utiliser** : Des listes organisées pour la clarté
• **Inclure** : Des fréquences et responsabilités si pertinentes
""",
            "Volume des données": """
## ✍️ STYLE POUR CETTE SECTION :
• **Ton** : Technique mais compréhensible
• **Structure** : Estimation → Impact → Optimisation → Plan
• **Inclure** : Des chiffres concrets quand possible
• **Éviter** : Le jargon technique excessif
""",
            "Écarts critiques et interfaces": """
## ✍️ STYLE POUR CETTE SECTION :
• **Ton** : Proactif et solution-oriented
• **Structure** : Écart → Solution BC → Plan de correction
• **Prioriser** : Par impact business
• **Inclure** : Des échéances réalistes
"""
        }
        
        return styles.get(section_title, """
## ✍️ STYLE GÉNÉRAL :
• Professionnel consultant
• Clair et concis
• Orienté solutions
• Cohérent avec le reste du document
""")
    
    def _clean_response(self, response: str, section_title: str) -> str:
        """Nettoie la réponse du LLM"""
        if not response:
            return ""
        
        # Supprimer les préfixes indésirables
        prefixes_to_remove = [
            "Ton analyse consultant :", "Réponse :", "Analyse :", 
            "Consultant :", "✍️ TA RÉPONSE :", "🎯 TON ANALYSE CONSULTANT :",
            f"Section {section_title} :", f"**{section_title}** :"
        ]
        
        for prefix in prefixes_to_remove:
            if response.lower().startswith(prefix.lower()):
                response = response[len(prefix):].strip()
        
        # Supprimer les artefacts comme [. ].
        response = re.sub(r'\[\.\s*\]\.?', '', response)
        response = re.sub(r'\[\.\]', '', response)
        
        # Corriger les espaces doubles dans les références de sections
        response = re.sub(r'section\s+(\d+)\.\s+(\d+)', r'section \1.\2', response, flags=re.IGNORECASE)
        
        # Supprimer les lignes vides multiples
        response = re.sub(r'\n\s*\n\s*\n+', '\n\n', response)
        
        return response.strip()
    
    def _coordinate_naturally(self, generated_text: str, 
                            section_id: str, section_title: str) -> str:
        """Coordonne le texte de manière naturelle avec la mémoire"""
        
        if not generated_text or len(generated_text.split()) < 10:
            return generated_text
        
        # 1. Détecter les phrases principales
        sentences = re.split(r'(?<=[.!?])\s+', generated_text)
        coordinated_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence.split()) < 4:
                if sentence:
                    coordinated_sentences.append(sentence)
                continue
            
            # 2. Analyser la phrase pour les concepts clés
            main_concept = self._extract_main_concept(sentence)
            
            if main_concept:
                # 3. Consulter la mémoire
                decision = self.memory.should_repeat_concept(main_concept, section_id)
                
                # 4. Appliquer la décision de manière naturelle
                if decision["action"] in ["reference", "reference_light"]:
                    # Ajouter une référence naturelle
                    if decision["action"] == "reference":
                        # Concept important - référence explicite
                        reference = f" (comme mentionné en section {decision['reference_to']})"
                        # Insérer avant la ponctuation finale
                        if sentence.endswith('.'):
                            sentence = sentence[:-1] + reference + '.'
                        else:
                            sentence = sentence + reference
                        self.memory.stats["cross_references_added"] += 1
                    else:
                        # Référence légère
                        reference = f" (cf. section {decision['reference_to']})"
                        if sentence.endswith('.'):
                            sentence = sentence[:-1] + reference + '.'
                        else:
                            sentence = sentence + reference
                        self.memory.stats["cross_references_added"] += 1
            
            coordinated_sentences.append(sentence)
        
        # 5. Reconstruire le texte
        if not coordinated_sentences:
            return generated_text
        
        coordinated_text = ' '.join(coordinated_sentences)
        
        # 6. Assurer la cohérence des paragraphes
        if len(coordinated_text.split()) > 100:
            # Créer des paragraphes naturels
            words = coordinated_text.split()
            midpoint = len(words) // 2
            # Trouver un point de coupure naturel
            for i in range(midpoint - 20, midpoint + 20):
                if i > 0 and i < len(words) and words[i].endswith('.'):
                    words.insert(i + 1, '\n\n')
                    break
            
            coordinated_text = ' '.join(words)
        
        return coordinated_text
    
    def _extract_main_concept(self, sentence: str) -> Optional[str]:
        """Extrait le concept principal d'une phrase"""
        # Détecter les noms composés (déterminant + adjectif(s) + nom)
        patterns = [
            # Patterns pour les concepts métiers
            r'\b(?:un|une|le|la|les|des?|ce(?:tte)?|ces|mon|ton|son)\s+[\wÀ-ÿ\s-]+\b',
            # Patterns pour les processus
            r'\b(?:workflow|processus|procédure|système|module|fonctionnalité)\s+(?:de|d[ue]\s|pour\s)[\wÀ-ÿ\s-]+\b',
            # Patterns pour les documents
            r'\b(?:document|rapport|fiche|état|formulaire|contrat)\s+(?:de|d[ue]\s)[\wÀ-ÿ\s-]+\b',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            if matches:
                # Prendre le match le plus long
                matches.sort(key=len, reverse=True)
                concept = matches[0].strip()
                
                # Filtrer les concepts trop courts ou trop longs
                words = concept.split()
                if 2 <= len(words) <= 6:
                    return concept
        
        return None
    
    def _final_cleanup(self, text: str) -> str:
        """Nettoyage final du texte"""
        if not text:
            return ""
        
        # Supprimer les artefacts restants
        text = re.sub(r'\s+\.', '.', text)
        text = re.sub(r'\.\s*\.', '.', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Assurer une majuscule au début
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        
        # Assurer un point à la fin si nécessaire
        if text and not text.endswith(('.', '!', '?')):
            text = text.rstrip() + '.'
        
        # Limiter la longueur
        words = text.split()
        if len(words) > 300:
            # Trouver un point de coupure naturel
            cut_point = 280
            for i in range(cut_point - 20, cut_point + 20):
                if i < len(words) and words[i].endswith('.'):
                    cut_point = i + 1
                    break
            
            text = ' '.join(words[:cut_point]) + ' [...]'
        
        return text.strip()
    
    def _improved_fallback(self, section_title: str, 
                         specific_context: Dict) -> str:
        """Génération de fallback améliorée"""
        
        if not specific_context.get("has_content", True):
            return f"[INFORMATION MANQUANTE pour {section_title}]"
        
        # Templates naturels
        natural_templates = {
            "Contexte et hypothèses": """Le client présente une situation nécessitant une optimisation de ses processus. D'après les informations disponibles, les principaux enjeux identifiés concernent l'amélioration de l'efficacité opérationnelle et de la traçabilité.

Plusieurs hypothèses peuvent être formulées pour ce projet : une configuration standard de Business Central devrait répondre à la majorité des besoins, une formation adaptée sera nécessaire pour les utilisateurs, et les données historiques semblent disponibles pour la migration.""",
            
            "Principales règles de gestion": """Plusieurs règles métiers ont été identifiées comme critiques. Parmi celles-ci, on note notamment la nécessité de workflows d'approbation formalisés et de contrôles automatisés sur les données.

L'implémentation dans Business Central nécessitera la configuration des modules concernés, le paramétrage des validations et la définition des profils utilisateurs appropriés.""",
            
            "Documents et statistiques": """Pour un suivi efficace, plusieurs documents et indicateurs sont recommandés. Les documents essentiels incluent les fiches de suivi et les rapports d'activité. 

Les principaux KPIs à suivre concernent le taux de complétion des processus et le temps de traitement moyen. Business Central offre des outils de reporting adaptés pour ce suivi.""",
            
            "Volume des données": """L'analyse préliminaire suggère une augmentation modérée du volume des données avec les nouveaux processus. Cette augmentation devrait rester dans les limites de capacité du système avec une optimisation adéquate.

Des stratégies d'optimisation peuvent être mises en place, incluant l'archivage périodique et l'indexation appropriée des données fréquemment consultées.""",
            
            "Écarts critiques et interfaces": """Plusieurs écarts ont été identifiés entre les besoins métiers et les fonctionnalités standard. Les plus critiques concernent les interfaces avec des systèmes externes et les règles métiers spécifiques.

Des solutions existent dans Business Central ou via des développements complémentaires pour adresser ces écarts. Un plan de correction peut être établi selon les priorités business."""
        }
        
        template = natural_templates.get(section_title)
        if not template:
            # Template générique naturel
            context_preview = specific_context['filtered_text'][:150] + '...' if specific_context['filtered_text'] else 'informations limitées'
            template = f"""Analyse pour la section '{section_title}' :

D'après le contexte client disponible ({context_preview}), plusieurs éléments méritent attention. Une approche structurée avec Business Central permettrait d'adresser les besoins identifiés tout en maintenant la cohérence globale du système."""
        
        return template


# Singleton pour usage global
coordinated_generator = CoordinatedSectionGenerator()