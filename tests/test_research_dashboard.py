from pathlib import Path
import pytest
from generate_research_dashboard import build_dashboard, collect_sections, read_csv, safe_repo_file

def test_missing_artifacts_are_reported_without_fabricated_metrics(tmp_path):
    sections = collect_sections(tmp_path)
    assert sections and all(not item["available"] for item in sections)
    html_path, md_path = build_dashboard(tmp_path, tmp_path / "dashboard")
    assert "Not available" in html_path.read_text(encoding="utf-8")
    assert "Not available" in md_path.read_text(encoding="utf-8")
    expected_count = len(sections)
    assert f"0 of {expected_count} result tables" in html_path.read_text(encoding="utf-8")

def test_csv_values_are_html_escaped(tmp_path):
    folder = tmp_path / "comparison"
    folder.mkdir()
    csv_path = folder / "model_comparison_metrics.csv"
    csv_path.write_text('model,mse,mae,psnr_db\n"<script>alert(1)</script>",0.1,0.2,12.3\n', encoding="utf-8")
    headers, rows = read_csv(csv_path)
    assert headers[0] == "model" and rows[0][1] == "0.1"
    html_path, _ = build_dashboard(tmp_path, tmp_path / "dashboard")
    document = html_path.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document
    assert "<script>alert(1)</script>" not in document

def test_image_artifacts_use_relative_links(tmp_path):
    folder = tmp_path / "evaluation" / "image_quality"
    folder.mkdir(parents=True)
    (folder / "preview.png").write_bytes(b"placeholder")
    html_path, md_path = build_dashboard(tmp_path, tmp_path / "dashboard")
    document = html_path.read_text(encoding="utf-8")
    assert "../evaluation/image_quality/preview.png" in document
    assert "https://" not in document
    assert "preview.png" in md_path.read_text(encoding="utf-8")

def test_path_traversal_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        safe_repo_file(tmp_path, "../outside.csv")

def test_empty_csv_is_unavailable(tmp_path):
    folder = tmp_path / "evaluation"
    folder.mkdir()
    (folder / "denoising_metrics.csv").write_text("a,b\n", encoding="utf-8")
    result = next(x for x in collect_sections(tmp_path) if x["title"] == "Denoising evaluation")
    assert not result["available"] and "no data rows" in result["error"]
