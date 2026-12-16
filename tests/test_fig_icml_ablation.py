import json
import random
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.transforms import Bbox
from matplotlib.text import Text



ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SCRIPT = ROOT / "scripts" / "fig_icml_ablation.py"
# the paper's figure data (aggregates only); tests that need it skip when the paper repository is not beside this one
DATA = Path.home() / "research/drafts/stamp/sections/generated/fig_data.json"
needs_data = pytest.mark.skipif(not DATA.is_file(), reason="paper fig_data.json not present")

import fig_icml_ablation as fig2  # noqa: E402


def run_script(data, out, show_pending=False):
    command = [sys.executable, str(SCRIPT), "--data", str(data), "--out", str(out)]
    if show_pending:
        command.append("--show-pending")
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert out.is_file() and out.stat().st_size > 0
    png = out.with_suffix(".png")
    assert png.is_file() and png.stat().st_size > 0


def synthetic_data(with_arms=True):
    rng = random.Random(40)
    students = {}
    for student in fig2.STUDENTS:
        arms = {}
        if with_arms:
            arm_keys = {arm for row in fig2.rows_for(student) for arm in row.arms}
            arm_keys.add("future_arm")
            for arm in arm_keys:
                arms[arm] = [
                    {"seed": seed, "p2c": rng.uniform(0.2, 0.9), "rand": rng.uniform(0.2, 0.9), "p2": None}
                    for seed in range(2)
                ]
        students[student] = {
            "base": {"p2c": rng.uniform(0.2, 0.9), "rand": rng.uniform(0.2, 0.9)},
            "arms": arms,
        }
    return {"ablation": {"teacher": {"p2c": 0.8, "rand": 0.02}, **students}}


@needs_data
def test_real_data_with_and_without_pending(tmp_path):
    for pending in (False, True):
        out = tmp_path / f"real-{pending}.pdf"
        run_script(DATA, out, pending)


def test_synthetic_complete_and_missing_arms(tmp_path):
    complete = tmp_path / "complete.json"
    complete.write_text(json.dumps(synthetic_data(True)))
    run_script(complete, tmp_path / "complete.pdf")

    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps(synthetic_data(False)))
    run_script(missing, tmp_path / "missing.pdf", show_pending=True)


def test_students_have_identical_row_order():
    smol = [(row.group, row.label) for row in fig2.rows_for("SmolLM3-3B")]
    qwen = [(row.group, row.label) for row in fig2.rows_for("Qwen3-4B")]
    assert smol == qwen
    assert len(smol) == len(set(smol))


def assert_no_rendered_text_or_dot_overlap(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out_of_view = set()
    for ax in fig.axes:
        xlo, xhi = sorted(ax.get_xlim())
        for tick in ax.xaxis.majorTicks:
            if not xlo <= tick.get_loc() <= xhi:
                out_of_view.add(tick.label1)
    texts = [artist for artist in fig.findobj(match=Text)
             if artist.get_visible() and artist.get_text().strip() and artist not in out_of_view]
    boxes = [(artist.get_text(), artist.get_window_extent(renderer=renderer)) for artist in texts]
    for i, (label_a, box_a) in enumerate(boxes):
        for label_b, box_b in boxes[i + 1:]:
            assert not box_a.overlaps(box_b), f"text overlap: {label_a!r} and {label_b!r}"

    radius = 3.5 * fig.dpi / 72 / 2
    for line in fig.findobj(match=lambda artist: artist.get_gid() == "ablation-seed"):
        x, y = line.get_xydata()[0]
        px, py = line.axes.transData.transform((x, y))
        dot = Bbox.from_bounds(px - radius, py - radius, 2 * radius, 2 * radius)
        for label, box in boxes:
            assert not box.overlaps(dot), f"text/dot overlap: {label!r}"


def test_rendered_layout_has_no_text_or_dot_overlap():
    sets = [synthetic_data(True)["ablation"], synthetic_data(False)["ablation"]]
    if DATA.is_file():
        sets.append(json.loads(DATA.read_text())["ablation"])
    for data in sets:
        for pending in (False, True):
            if not pending and not any(data[s]["arms"] for s in fig2.STUDENTS):
                continue
            fig = fig2.make_figure(data, show_pending=pending)
            try:
                assert fig.get_size_inches()[0] == pytest.approx(6.75)
                assert_no_rendered_text_or_dot_overlap(fig)
            finally:
                plt.close(fig)


def test_not_run_cells_only_where_an_arm_is_not_planned():
    rows = fig2.rows_for("Qwen3-4B")
    assert all("Qwen3-4B" not in r.students for r in rows if r.group == "which teacher heads")
    assert all(set(r.students) == set(fig2.STUDENTS) for r in rows if r.group != "which teacher heads" and r.arms != ("mech_uniform_t1",))

