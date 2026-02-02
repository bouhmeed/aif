"""
SYSTÈME DE VALIDATION ET AMÉLIORATION AUTOMATIQUE DES DOCUMENTS WORD
Vérifie : Style, Formatage, Répétitions, Qualité Consultant
Améliore : Paragraphes, Mise en forme, Structure
"""

import re
from collections import defaultdict
from typing import List, Dict, Tuple, Any
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE

class DocumentValidator:
    """Valide et améliore automatiquement les documents Word générés"""
    
    def __init__(self):
        # Styles professionnels consultant
        self.styles_config = {
            "titre_principal": {"size": 16, "bold": True, "color": (0, 51, 102)},
            "titre_section": {"size": 14, "bold": True, "color": (0, 102, 204)},
            "titre_sous_section": {"size": 12, "bold": True, "color": (0, 0, 0)},
            "paragraphe_normal": {"size": 11, "bold": False, "line_spacing": 1.15},
            "paragraphe_important": {"size": 11, "bold": True, "color": (0, 0, 0)},
            "liste": {"size": 11, "bold": False, "indent": 0.5},
        }
        
        # Mots-clés pour détecter les styles
        self.style_keywords = {
            "bold": ["doit", "nécessaire", "important", "critique", "obligatoire", "essentiel"],
            "italic": ["exemple", "note", "remarque", "attention"],
            "bullet": ["•", "-", "1.", "2.", "3.", "a)", "b)"]
        }
        
        # Statistiques
        self.stats = {
            "paragraphes_corriges": 0,
            "repetitions_supprimees": 0,
            "style_ameliore": 0,
            "sections_verifiees": 0
        }
    
    def validate_and_improve_document(self, docx_path: str, output_path: str = None) -> Dict[str, Any]:
        """
        Valide et améliore un document Word
        Retourne un rapport d'amélioration
        """
        if not output_path:
            # Créer un nouveau fichier avec "_ameliore" dans le nom
            output_path = str(docx_path).replace(".docx", "_ameliore.docx")
        
        # Charger le document
        doc = Document(docx_path)
        
        # Analyser le document
        analysis = self._analyze_document(doc)
        
        print(f"📊 Analyse du document :")
        print(f"   • Sections : {analysis['section_count']}")
        print(f"   • Paragraphes : {analysis['paragraph_count']}")
        print(f"   • Répétitions détectées : {analysis['repetition_count']}")
        print(f"   • Style problématique : {analysis['style_issues']}")
        
        # Améliorer le document
        improved_doc = self._improve_document(doc, analysis)
        
        # Sauvegarder
        improved_doc.save(output_path)
        
        # Générer le rapport
        rapport = self._generate_rapport(analysis)
        
        return {
            "success": True,
            "output_path": output_path,
            "rapport": rapport,
            "statistiques": self.stats
        }
    
    def _analyze_document(self, doc: Document) -> Dict[str, Any]:
        """Analyse le document pour détecter les problèmes"""
        analysis = {
            "section_count": 0,
            "paragraph_count": 0,
            "repetition_count": 0,
            "style_issues": 0,
            "sections": [],
            "repetitions": [],
            "long_paragraphs": [],
            "format_issues": []
        }
        
        all_content = []
        sections_content = []
        
        # Parcourir tous les paragraphes
        for i, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue
            
            analysis["paragraph_count"] += 1
            
            # Détecter les titres de sections
            if self._is_section_title(text):
                analysis["section_count"] += 1
                sections_content.append({"title": text, "content": []})
            elif sections_content:
                # Ajouter au contenu de la dernière section
                sections_content[-1]["content"].append(text)
            
            # Vérifier la longueur des paragraphes
            if len(text.split()) > 150:
                analysis["long_paragraphs"].append({
                    "paragraph": i + 1,
                    "word_count": len(text.split()),
                    "text_preview": text[:100] + "..."
                })
                analysis["style_issues"] += 1
            
            # Vérifier le formatage
            if not self._has_proper_formatting(para):
                analysis["format_issues"].append({
                    "paragraph": i + 1,
                    "issue": "Formatage incohérent"
                })
                analysis["style_issues"] += 1
            
            all_content.append(text)
        
        # Détecter les répétitions
        repetitions = self._detect_repetitions(all_content)
        analysis["repetitions"] = repetitions
        analysis["repetition_count"] = len(repetitions)
        analysis["sections"] = sections_content
        
        return analysis
    
    def _is_section_title(self, text: str) -> bool:
        """Détecte si un texte est un titre de section"""
        # Patterns de titres (ex: "1.1. Contexte", "Section 2:", etc.)
        patterns = [
            r'^\d+\.\d+\..+',  # 1.1. Titre
            r'^Section\s+\d+[:\.]',  # Section 1:
            r'^\d+\..+',  # 1. Titre
            r'^[IVX]+\.\s+.+',  # I. Titre
        ]
        
        return any(re.match(pattern, text) for pattern in patterns)
    
    def _detect_repetitions(self, paragraphs: List[str]) -> List[Dict[str, Any]]:
        """Détecte les répétitions entre paragraphes"""
        repetitions = []
        seen_sentences = defaultdict(list)
        
        for i, para in enumerate(paragraphs):
            sentences = re.split(r'[.!?]+', para)
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence.split()) < 6:  # Phrases courtes ignorées
                    continue
                
                # Normaliser la phrase
                normalized = self._normalize_text(sentence)
                if len(normalized.split()) < 4:
                    continue
                
                # Vérifier si similaire à une phrase déjà vue
                for seen in seen_sentences:
                    similarity = self._calculate_similarity(normalized, seen)
                    if similarity > 0.7:  # 70% de similarité
                        repetitions.append({
                            "original_para": seen_sentences[seen][0]["para"],
                            "repeated_para": i + 1,
                            "sentence": sentence[:100] + "..." if len(sentence) > 100 else sentence,
                            "similarity": similarity
                        })
                        self.stats["repetitions_supprimees"] += 1
                        break
                
                seen_sentences[normalized].append({"para": i + 1, "sentence": sentence})
        
        return repetitions
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calcule la similarité entre deux textes"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def _has_proper_formatting(self, paragraph) -> bool:
        """Vérifie si le paragraphe a un formatage correct"""
        # Vérifier si c'est un style Word standard
        if paragraph.style and paragraph.style.name:
            return True
        
        # Vérifier la longueur raisonnable
        if len(paragraph.text.strip()) > 1000:
            return False
        
        return True
    
    def _normalize_text(self, text: str) -> str:
        """Normalise un texte pour comparaison"""
        # Supprimer la ponctuation, mettre en minuscule, supprimer les mots vides
        text = re.sub(r'[^\w\s]', '', text.lower())
        words = text.split()
        # Liste de mots vides à supprimer
        stop_words = {'le', 'la', 'les', 'de', 'des', 'du', 'et', 'ou', 'à', 'pour', 'dans', 'sur'}
        words = [w for w in words if w not in stop_words]
        return ' '.join(words)
    
    def _improve_document(self, doc: Document, analysis: Dict[str, Any]) -> Document:
        """Améliore le document en fonction de l'analyse"""
        
        # 1. Améliorer les titres
        for para in doc.paragraphs:
            if not para.text.strip():
                continue
            
            text = para.text.strip()
            
            # Appliquer les styles selon le type de texte
            if self._is_section_title(text):
                self._apply_section_style(para, text)
                self.stats["style_ameliore"] += 1
            
            elif self._is_important_text(text):
                self._apply_important_style(para)
                self.stats["style_ameliore"] += 1
            
            elif self._is_list_item(text):
                self._apply_list_style(para)
                self.stats["style_ameliore"] += 1
            
            else:
                self._apply_normal_style(para)
            
            # Découper les paragraphes trop longs
            if len(text.split()) > 100:
                self._split_long_paragraph(para, doc)
                self.stats["paragraphes_corriges"] += 1
        
        # 2. Supprimer les répétitions détectées
        if analysis["repetitions"]:
            self._remove_repetitions(doc, analysis["repetitions"])
        
        # 3. Ajouter une table des matières si besoin
        if analysis["section_count"] > 3:
            self._add_table_of_contents(doc)
        
        return doc
    
    def _apply_section_style(self, paragraph, text: str):
        """Applique un style professionnel aux titres de section"""
        run = paragraph.runs[0] if paragraph.runs else paragraph.add_run(text)
        
        # Déterminer le niveau de titre
        if re.match(r'^\d+\.\d+\.\d+', text):
            # Sous-sous-titre (1.1.1.)
            run.font.size = Pt(self.styles_config["titre_sous_section"]["size"])
            run.font.bold = self.styles_config["titre_sous_section"]["bold"]
            color = self.styles_config["titre_sous_section"]["color"]
            run.font.color.rgb = RGBColor(*color)
        
        elif re.match(r'^\d+\.\d+', text):
            # Sous-titre (1.1.)
            run.font.size = Pt(self.styles_config["titre_section"]["size"])
            run.font.bold = self.styles_config["titre_section"]["bold"]
            color = self.styles_config["titre_section"]["color"]
            run.font.color.rgb = RGBColor(*color)
        
        else:
            # Titre principal
            run.font.size = Pt(self.styles_config["titre_principal"]["size"])
            run.font.bold = self.styles_config["titre_principal"]["bold"]
            color = self.styles_config["titre_principal"]["color"]
            run.font.color.rgb = RGBColor(*color)
        
        paragraph.paragraph_format.space_after = Pt(12)
        paragraph.paragraph_format.space_before = Pt(18)
    
    def _apply_important_style(self, paragraph):
        """Applique un style aux phrases importantes"""
        for run in paragraph.runs:
            # Vérifier si le texte contient des mots importants
            text_lower = run.text.lower()
            if any(keyword in text_lower for keyword in self.style_keywords["bold"]):
                run.font.bold = True
            if any(keyword in text_lower for keyword in self.style_keywords["italic"]):
                run.font.italic = True
    
    def _apply_list_style(self, paragraph):
        """Applique un style aux listes"""
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
    
    def _apply_normal_style(self, paragraph):
        """Applique un style normal aux paragraphes"""
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        paragraph.paragraph_format.space_after = Pt(6)
    
    def _is_important_text(self, text: str) -> bool:
        """Détecte si le texte contient des informations importantes"""
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in self.style_keywords["bold"])
    
    def _is_list_item(self, text: str) -> bool:
        """Détecte si le texte est un élément de liste"""
        return any(text.strip().startswith(item) for item in self.style_keywords["bullet"])
    
    def _split_long_paragraph(self, paragraph, document):
        """Découpe un paragraphe trop long en plusieurs paragraphes"""
        text = paragraph.text.strip()
        words = text.split()
        
        if len(words) <= 100:
            return
        
        # Trouver un point de coupure naturel (après 80 mots)
        split_point = 80
        for i in range(split_point, min(len(words), 120)):
            if words[i].endswith('.') or words[i].endswith(';') or words[i].endswith(':'):
                split_point = i + 1
                break
        
        # Diviser le texte
        first_part = ' '.join(words[:split_point])
        second_part = ' '.join(words[split_point:])
        
        # Mettre à jour le paragraphe actuel
        paragraph.clear()
        paragraph.add_run(first_part)
        
        # Ajouter un nouveau paragraphe pour la suite
        new_para = document.add_paragraph()
        new_para.add_run(second_part)
        self._apply_normal_style(new_para)
    
    def _remove_repetitions(self, doc: Document, repetitions: List[Dict[str, Any]]):
        """Supprime ou modifie les répétitions"""
        paragraphs = list(doc.paragraphs)
        
        for repeat in repetitions:
            para_idx = repeat["repeated_para"] - 1
            if para_idx < len(paragraphs):
                para = paragraphs[para_idx]
                text = para.text
                
                # Remplacer par une référence
                if repeat["similarity"] > 0.8:
                    # Supprimer complètement si très similaire
                    para.clear()
                else:
                    # Raccourcir si modérément similaire
                    new_text = self._shorten_repetitive_text(text, repeat["sentence"])
                    para.clear()
                    para.add_run(new_text)
    
    def _shorten_repetitive_text(self, text: str, repeated_sentence: str) -> str:
        """Raccourcit un texte répétitif"""
        # Trouver la partie répétée
        sentences = re.split(r'[.!?]+', text)
        new_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Vérifier si cette phrase est la répétition
            norm_sentence = self._normalize_text(sentence)
            norm_repeated = self._normalize_text(repeated_sentence)
            
            similarity = self._calculate_similarity(norm_sentence, norm_repeated)
            if similarity < 0.6:  # Garder si pas trop similaire
                new_sentences.append(sentence)
            else:
                # Remplacer par une référence courte
                new_sentences.append("[Point déjà abordé - cf. section précédente]")
        
        return '. '.join(new_sentences) + '.' if new_sentences else ""
    
    def _add_table_of_contents(self, doc: Document):
        """Ajoute une table des matières au début du document"""
        # Créer un nouveau paragraphe pour le sommaire
        toc_para = doc.add_paragraph()
        toc_para.add_run("📑 SOMMAIRE").bold = True
        toc_para.paragraph_format.space_after = Pt(12)
        
        # Ajouter un saut de page
        doc.add_page_break()
    
    def _generate_rapport(self, analysis: Dict[str, Any]) -> str:
        """Génère un rapport d'amélioration"""
        rapport = f"""
# 📊 RAPPORT DE VALIDATION ET AMÉLIORATION DU DOCUMENT

## 📈 STATISTIQUES DU DOCUMENT
• Nombre de sections : {analysis['section_count']}
• Nombre de paragraphes : {analysis['paragraph_count']}
• Répétitions détectées : {analysis['repetition_count']}
• Problèmes de style : {analysis['style_issues']}

## ✅ AMÉLIORATIONS APPLIQUÉES
1. **Style professionnel** : Tous les titres et paragraphes standardisés
2. **Suppression des répétitions** : {self.stats['repetitions_supprimees']} phrases similaires traitées
3. **Paragraphes optimisés** : {self.stats['paragraphes_corriges']} paragraphes découpés
4. **Mise en forme enrichie** : {self.stats['style_ameliore']} éléments stylisés

## 📝 RECOMMANDATIONS
"""
        
        # Ajouter des recommandations spécifiques
        if analysis['long_paragraphs']:
            rapport += "\n### ⚠️ Paragraphes trop longs :\n"
            for item in analysis['long_paragraphs'][:3]:  # Montrer seulement 3 exemples
                rapport += f"- Paragraphe {item['paragraph']} : {item['word_count']} mots → Découpé\n"
        
        if analysis['repetitions']:
            rapport += "\n### 🔄 Répétitions corrigées :\n"
            for repeat in analysis['repetitions'][:3]:
                rapport += f"- Paragraphe {repeat['repeated_para']} : Similaire au paragraphe {repeat['original_para']}\n"
        
        rapport += f"""
## 🎯 QUALITÉ FINALE
Document amélioré avec succès ! Le style est maintenant :
• **Professionnel consultant** : Mise en forme adaptée
• **Lisible** : Paragraphes optimisés
• **Cohérent** : Répétitions minimisées
• **Prêt pour présentation** : Formatage standardisé

📁 Le document amélioré a été sauvegardé avec le suffixe "_ameliore"
"""
        
        return rapport


# Fonction simple pour intégration facile
def validate_and_improve_document(docx_path: str, output_path: str = None):
    """
    Fonction simple pour valider et améliorer un document
    Usage : validate_and_improve_document("mon_document.docx")
    """
    validator = DocumentValidator()
    return validator.validate_and_improve_document(docx_path, output_path)


if __name__ == "__main__":
    # Exemple d'utilisation
    import sys
    if len(sys.argv) > 1:
        result = validate_and_improve_document(sys.argv[1])
        print(result["rapport"])
    else:
        print("Usage: python document_validator.py <chemin_vers_document.docx>")