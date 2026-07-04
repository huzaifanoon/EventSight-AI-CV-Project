"""PDF report generation for EventSight analyses."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fpdf import FPDF


class ReportGenerator:
    """Generate professional EventSight PDF reports with FPDF2."""

    PRIMARY_TEAL = (0, 180, 166)
    SECONDARY_CORAL = (232, 87, 42)
    DARK = (26, 26, 46)
    LIGHT_GRAY = (245, 247, 250)
    TEXT_GRAY = (72, 76, 85)

    LOW_TIP = "Consider increasing engagement activities to draw crowd to underutilized zones."
    MEDIUM_TIP = "Crowd distribution is optimal. Monitor entry points for flow."
    HIGH_TIP = "Recommend immediate crowd flow management. Open additional zones."

    def __init__(self) -> None:
        self.pdf = FPDF(orientation="P", unit="mm", format="A4")
        self.pdf.core_fonts_encoding = "cp1252"
        self.pdf.set_auto_page_break(auto=True, margin=16)
        self.page_width = 210
        self.margin = 14
        self.content_width = self.page_width - (self.margin * 2)

    def generate(
        self,
        scene_summary: dict[str, Any],
        annotated_image_np: np.ndarray,
        heatmap_image_np: np.ndarray,
        output_path: str,
    ) -> str:
        """Create a complete EventSight PDF report and save it."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as temp_dir:
            annotated_path = Path(temp_dir) / "annotated.jpg"
            heatmap_path = Path(temp_dir) / "heatmap.jpg"
            self._save_temp_jpeg(annotated_image_np, annotated_path)
            self._save_temp_jpeg(heatmap_image_np, heatmap_path)

            self._add_cover_page()
            self._add_detection_page(scene_summary, annotated_path)
            self._add_heatmap_page(scene_summary, heatmap_path)
            self._add_vqa_page(scene_summary)
            self._add_recommendations_page(scene_summary)

            self.pdf.output(str(output))

        return str(output)

    def _add_cover_page(self) -> None:
        self.pdf.add_page()
        self.pdf.set_fill_color(*self.PRIMARY_TEAL)
        self.pdf.rect(0, 0, self.page_width, 42, style="F")

        self.pdf.set_text_color(255, 255, 255)
        self.pdf.set_font("Helvetica", "B", 24)
        self.pdf.set_xy(self.margin, 13)
        self.pdf.cell(0, 10, "EventSight Analytics Report", border=0, ln=1)

        self.pdf.set_text_color(*self.DARK)
        self.pdf.set_font("Helvetica", "B", 18)
        self.pdf.set_xy(self.margin, 62)
        self.pdf.cell(0, 10, "AI-Powered Event Intelligence", border=0, ln=1)

        self.pdf.set_font("Helvetica", "", 11)
        self.pdf.set_text_color(*self.TEXT_GRAY)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.pdf.set_xy(self.margin, 82)
        self.pdf.cell(0, 8, f"Report generated: {timestamp}", border=0, ln=1)

        self.pdf.set_xy(self.margin, 108)
        self.pdf.multi_cell(
            self.content_width,
            8,
            "COMSATS / project credits: Usbah Saleem & Muhammad Huzaifa — BSCS Sem 6",
        )

        self.pdf.set_draw_color(*self.SECONDARY_CORAL)
        self.pdf.set_line_width(1.2)
        self.pdf.line(self.margin, 134, self.page_width - self.margin, 134)

    def _add_detection_page(
        self,
        scene_summary: dict[str, Any],
        annotated_path: Path,
    ) -> None:
        self.pdf.add_page()
        self._section_header("Crowd Detection Analysis")
        self._insert_image_fit_width(annotated_path, y=34, max_height=130)

        count_method = scene_summary.get("count_method", "yolo_boxes")
        raw_count = scene_summary.get("raw_person_count", scene_summary.get("person_count", 0))
        people_label = "People Estimated" if count_method == "dense_crowd_estimate" else "People Detected"

        stats = [
            (people_label, scene_summary.get("person_count", 0)),
            ("Raw YOLO Person Boxes", raw_count),
            ("Object Categories", len(scene_summary.get("object_counts", {}) or {})),
            ("FPS", f"{float(scene_summary.get('fps_estimate', 0.0) or 0.0):.1f}"),
            ("Crowd Density", scene_summary.get("crowd_density_label", "Unknown")),
            ("Safety Level", scene_summary.get("safety_level", "Unknown")),
            ("Occupancy %", f"{float(scene_summary.get('occupancy_pct', 0.0) or 0.0):.1f}%"),
        ]
        self._stats_table(stats, y=176)

    def _add_heatmap_page(
        self,
        scene_summary: dict[str, Any],
        heatmap_path: Path,
    ) -> None:
        self.pdf.add_page()
        self._section_header("Scene Segmentation & Density Heatmap")
        self._insert_image_fit_width(heatmap_path, y=34, max_height=150)

        stats = [
            (
                "Space Utilization %",
                f"{float(scene_summary.get('space_utilization', 0.0) or 0.0):.1f}%",
            ),
            ("Number of Zones", scene_summary.get("num_segments", 0)),
            (
                "Largest Zone Area %",
                f"{float(scene_summary.get('largest_zone_area', 0.0) or 0.0):.1f}%",
            ),
        ]
        self._stats_table(stats, y=194)

    def _add_vqa_page(self, scene_summary: dict[str, Any]) -> None:
        self.pdf.add_page()
        self._section_header("AI Scene Intelligence")

        vqa_answers = scene_summary.get("vqa_answers", {}) or {}
        self.pdf.set_y(34)
        if not vqa_answers:
            self.pdf.set_font("Helvetica", "", 11)
            self.pdf.set_text_color(*self.TEXT_GRAY)
            self.pdf.multi_cell(self.content_width, 7, "No BLIP-2 VQA answers are available.")
            return

        for question, answer in vqa_answers.items():
            self.pdf.set_font("Helvetica", "B", 10)
            self.pdf.set_text_color(*self.PRIMARY_TEAL)
            self.pdf.multi_cell(self.content_width, 6, f"Q: {question}")
            self.pdf.set_font("Helvetica", "", 10)
            self.pdf.set_text_color(*self.TEXT_GRAY)
            self.pdf.multi_cell(self.content_width, 6, f"A: {answer}")
            self.pdf.ln(2)

    def _add_recommendations_page(self, scene_summary: dict[str, Any]) -> None:
        self.pdf.add_page()
        self._section_header("Event Management Insights")
        self.pdf.set_y(36)

        recommendation = scene_summary.get(
            "safety_recommendation",
            "Continue monitoring crowd flow and venue conditions.",
        )
        self.pdf.set_font("Helvetica", "B", 12)
        self.pdf.set_text_color(*self.DARK)
        self.pdf.cell(0, 8, "Safety Recommendation", border=0, ln=1)
        self.pdf.set_font("Helvetica", "", 11)
        self.pdf.set_text_color(*self.TEXT_GRAY)
        self.pdf.multi_cell(self.content_width, 7, str(recommendation))
        self.pdf.ln(8)

        density_label = str(scene_summary.get("crowd_density_label", "Unknown"))
        tips = self._density_tips(density_label)

        self.pdf.set_font("Helvetica", "B", 12)
        self.pdf.set_text_color(*self.DARK)
        self.pdf.cell(0, 8, "Recommended Actions", border=0, ln=1)
        self.pdf.set_font("Helvetica", "", 11)
        self.pdf.set_text_color(*self.TEXT_GRAY)
        for label, tip in tips:
            self.pdf.multi_cell(self.content_width, 7, f"- {label}: {tip}")

    def _section_header(self, title: str) -> None:
        self.pdf.set_fill_color(*self.PRIMARY_TEAL)
        self.pdf.rect(0, 0, self.page_width, 22, style="F")
        self.pdf.set_xy(self.margin, 7)
        self.pdf.set_font("Helvetica", "B", 15)
        self.pdf.set_text_color(255, 255, 255)
        self.pdf.cell(0, 8, title, border=0, ln=1)

    def _insert_image_fit_width(
        self,
        image_path: Path,
        y: float,
        max_height: float,
    ) -> None:
        width, height = self._image_size(image_path)
        draw_width = self.content_width
        draw_height = draw_width * height / width
        if draw_height > max_height:
            draw_height = max_height
            draw_width = draw_height * width / height

        x = (self.page_width - draw_width) / 2
        self.pdf.image(str(image_path), x=x, y=y, w=draw_width, h=draw_height)

    def _stats_table(self, stats: list[tuple[str, Any]], y: float) -> None:
        self.pdf.set_y(y)
        col_width = self.content_width / 2
        row_height = 12

        for index, (label, value) in enumerate(stats):
            x = self.margin + (index % 2) * col_width
            if index % 2 == 0 and index > 0:
                self.pdf.set_y(self.pdf.get_y() + row_height)
            current_y = self.pdf.get_y()

            self.pdf.set_xy(x, current_y)
            self.pdf.set_fill_color(*self.LIGHT_GRAY)
            self.pdf.set_draw_color(225, 229, 235)
            self.pdf.cell(col_width, row_height, "", border=1, fill=True)

            self.pdf.set_xy(x + 3, current_y + 2)
            self.pdf.set_font("Helvetica", "B", 8)
            self.pdf.set_text_color(*self.PRIMARY_TEAL)
            self.pdf.cell(col_width - 6, 4, str(label), border=0, ln=0)

            self.pdf.set_xy(x + 3, current_y + 6.5)
            self.pdf.set_font("Helvetica", "", 10)
            self.pdf.set_text_color(*self.DARK)
            self.pdf.cell(col_width - 6, 4, str(value), border=0, ln=0)

    def _density_tips(self, density_label: str) -> list[tuple[str, str]]:
        tips = {
            "low": ("Low", self.LOW_TIP),
            "medium": ("Medium", self.MEDIUM_TIP),
            "high": ("High", self.HIGH_TIP),
        }
        normalized = density_label.lower()
        ordered = [tips.get(normalized, tips["medium"])]
        ordered.extend(tip for key, tip in tips.items() if key != normalized)
        return ordered[:3]

    @staticmethod
    def _save_temp_jpeg(image_np: np.ndarray, output_path: Path) -> None:
        if not isinstance(image_np, np.ndarray):
            raise TypeError("report images must be numpy arrays.")
        if image_np.ndim != 3 or image_np.shape[2] not in (3, 4):
            raise ValueError("report images must have shape (H, W, 3) or (H, W, 4).")

        image_to_save = image_np
        if image_to_save.shape[2] == 4:
            image_to_save = cv2.cvtColor(image_to_save, cv2.COLOR_RGBA2BGR)

        success = cv2.imwrite(str(output_path), image_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not success:
            raise RuntimeError(f"Could not save temporary report image to {output_path}.")

    @staticmethod
    def _image_size(image_path: Path) -> tuple[int, int]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read temporary report image {image_path}.")
        height, width = image.shape[:2]
        return width, height
