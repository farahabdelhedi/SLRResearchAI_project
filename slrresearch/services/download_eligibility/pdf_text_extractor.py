
import pymupdf
import re

import pytesseract
import pytesseract
from PIL import Image
import io
from slrresearch.schemas.download_eligibility import (
    PDFPageText,
    PDFTextExtractionResult,
)


class PDFTextExtractor:
    """
    Extrait le texte d'un PDF page par page.
    """

    
    def extract(self, paper_id: str, file_path: str) -> PDFTextExtractionResult:
        pages = []
        ocr_pages = []
        page_errors = []

        try:
            with pymupdf.open(file_path) as document:

                for page_index, page in enumerate(document):
                    page_number = page_index + 1

                    # 1. Extraction du texte natif.
                    direct_text = page.get_text("text").strip()

                    # 2. Vérifier si le texte natif est exploitable.
                    direct_is_valid = not self._needs_ocr(direct_text)

                    # 3. Détecter les images intégrées.
                    has_images = self._page_has_images(page)

                    final_text = direct_text
                    extraction_method = "direct"
                    page_success = True

                    if has_images:
                        # 4. Extraire le texte des images uniquement.
                        image_text = self._extract_embedded_images_text(page)

                        if image_text:
                            # 5. Combiner le texte natif et le texte OCR.
                            if direct_is_valid:
                                final_text = (
                                    direct_text + "\n\n" + image_text
                                )
                                extraction_method = "mixed"
                            else:
                                final_text = image_text
                                extraction_method = "ocr"

                            ocr_pages.append(page_number)

                        elif not direct_is_valid:
                            final_text = ""
                            page_success = False
                            page_errors.append(
                                f"Page {page_number} : "
                                "aucun texte exploitable récupéré."
                            )

                    elif not direct_is_valid:
                        # Aucun texte exploitable et aucune image.
                        final_text = ""
                        page_success = False
                        page_errors.append(
                            f"Page {page_number} : "
                            "aucun texte exploitable ni image détectée."
                        )

                    # 6. Enregistrer la page.
                    pages.append(
                        PDFPageText(
                            page_number=page_number,
                            text=final_text,
                            extraction_method=extraction_method,
                            success=page_success,
                        )
                    )

            # 7. Construire le texte complet.
            full_text = "\n\n".join(
                page.text for page in pages if page.text
            )

            # 8. Déterminer la méthode globale.
            methods = {page.extraction_method for page in pages}

            if "mixed" in methods or (
                "direct" in methods and "ocr" in methods
            ):
                overall_method = "mixed"
            elif "ocr" in methods:
                overall_method = "ocr"
            else:
                overall_method = "direct"

            # 9. Retourner le résultat.
            return PDFTextExtractionResult(
                paper_id=paper_id,
                full_text=full_text,
                pages=pages,
                extraction_method=overall_method,
                ocr_pages=ocr_pages,
                success=all(page.success for page in pages),
                error=" | ".join(page_errors) if page_errors else None,
            )

        except Exception as exc:
            return PDFTextExtractionResult(
                paper_id=paper_id,
                full_text="",
                pages=pages,
                extraction_method="direct",
                ocr_pages=ocr_pages,
                success=False,
                error=f"Erreur lors de l'extraction du PDF : {exc}",
            )

    
    def _needs_ocr(self, text: str) -> bool:
        """
        Détecte un texte absent ou probablement mal extrait.

        Un texte court mais cohérent n'est pas considéré
        automatiquement comme nécessitant un OCR.
        """

        text = text.strip()

        # Aucun texte extrait.
        if not text:
            return True

        # Compter les caractères alphanumériques.
        alphanumeric_chars = [
            char for char in text
            if char.isalnum()
        ]

        # Aucun caractère exploitable.
        if not alphanumeric_chars:
            return True

        # Calculer la proportion de caractères lisibles.
        readable_chars = re.findall(
            r"[a-zA-ZÀ-ÿ0-9]",
            text,
        )

        readability_ratio = (
            len(readable_chars) / len(alphanumeric_chars)
        )

        # Détecter une extraction probablement incohérente.
        if readability_ratio < 0.70:
            return True

        return False

    def _page_has_images(self, page) -> bool:
        """
        Vérifie si une page PDF contient des images intégrées.
        """
        images = page.get_images(full=True)
        return len(images) > 0
    def _extract_with_ocr(self, page) -> str:
        """
        Convertit une page PDF en image puis extrait son texte
        avec Tesseract OCR.
        """
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))

        image_bytes = pixmap.tobytes("png")
        image = Image.open(io.BytesIO(image_bytes))

        text = pytesseract.image_to_string(
            image,
            lang="fra+eng",
        )

        return text.strip()

    def _extract_image_text(self, image_bytes: bytes) -> str:
        """
        Extrait le texte d'une image intégrée dans un PDF
        en utilisant Tesseract OCR.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))

            text = pytesseract.image_to_string(
                image,
                lang="fra+eng",
            )

            return text.strip()

        except Exception:
            return ""
    def _extract_embedded_images_text(self, page) -> str:
        """
        Extrait et combine le texte des images intégrées
        dans une page PDF.
        """
        extracted_texts = []
        seen_xrefs = set()

        for image_info in page.get_images(full=True):
            xref = image_info[0]

            # Éviter de traiter deux fois la même image.
            if xref in seen_xrefs:
                continue

            seen_xrefs.add(xref)

            try:
                image_data = page.parent.extract_image(xref)
                image_bytes = image_data["image"]

                text = self._extract_image_text(image_bytes)

                if text:
                    extracted_texts.append(text)

            except Exception:
                continue

        return "\n\n".join(extracted_texts)

