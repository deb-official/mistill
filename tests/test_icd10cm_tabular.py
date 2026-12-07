"""Run: python tests/test_icd10cm_tabular.py [path/to/icd10cm-tabular-2026.xml]  (or pytest). The synthetic tests need no file;
the spot checks on the real tabular run only when the path exists (data/icd10cm/icd10cm-tabular-2026.xml by default)."""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rebuttal"))
from icd10cm_tabular import Tabular  # noqa: E402

SYN = """<ICD10CM.tabular><chapter><section>
<diag><name>E10</name><desc>Type 1 diabetes</desc><diag><name>E10.9</name><desc>Type 1 without complications</desc></diag></diag>
<diag><name>E11</name><desc>Type 2 diabetes</desc><excludes1><note>type 1 diabetes mellitus (E10.-)</note><note>neonatal (P70.2)</note></excludes1>
  <diag><name>E11.9</name><desc>Type 2 without complications</desc><excludes1><note>in remission (E11.A)</note></excludes1></diag>
  <diag><name>E11.A</name><desc>Type 2 in remission</desc></diag></diag>
<diag><name>I21</name><desc>AMI</desc><diag><name>I21.0</name><desc>STEMI anterior</desc></diag><diag><name>I21.4</name><desc>NSTEMI</desc></diag><diag><name>I21.9</name><desc>AMI unspecified</desc></diag></diag>
<diag><name>I22</name><desc>Subsequent MI</desc><excludes1><note>acute MI (I21.0-I21.4)</note></excludes1><diag><name>I22.0</name><desc>subsequent STEMI</desc></diag></diag>
<diag><name>S42</name><desc>Fracture of shoulder</desc><sevenChrDef><extension char="A">initial</extension></sevenChrDef>
  <diag><name>S42.1</name><desc>scapula</desc><excludes1><note>fracture of clavicle (S42.0-)</note></excludes1><diag><name>S42.111</name><desc>displaced body right</desc></diag></diag>
  <diag><name>S42.0</name><desc>clavicle</desc><diag><name>S42.001</name><desc>clavicle right unspecified</desc></diag></diag></diag>
<diag><name>P70</name><desc>neonatal</desc><diag><name>P70.2</name><desc>neonatal diabetes</desc></diag></diag>
</section></chapter></ICD10CM.tabular>"""


def synthetic():
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(SYN); p = f.name
    t = Tabular(p)
    ps = t.partners("E11.9")
    assert "E10.9" in ps, ps                       # inherited from E11's note (prefix E10.-)
    assert "P70.2" in ps, ps                       # single code
    assert "E11.A" in ps, ps                       # own note
    assert ps[0] == "E11.A", ps                    # own note first, then inherited (E10.9 before P70.2 by code)
    assert ps[1] == "E10.9", ps
    assert "E11" not in ps and "E11.9" not in ps
    assert t.partners("I21.4") == ["I22.0"], t.partners("I21.4")       # reverse: I22's range names I21.0-I21.4
    assert "I21.9" not in t.partners("I21.4")                             # same subtree, never a partner
    assert t.partners("I21.9") == [], t.partners("I21.9")                 # outside the range
    assert t.partners("S42.111A") == ["S42.001A"], t.partners("S42.111A")  # 7th character carried over
    assert t.desc("S42.111A") == "displaced body right"
    assert t.related("E10.9", "E11.9") and not t.related("I21.4", "I21.9")
    os.unlink(p)
    print("synthetic: ok")


def real(path):
    t = Tabular(path)
    assert "E10.9" in t.partners("E11.9"), "E11.9 should pair with E10.9 via E11's Excludes1"
    assert "Z95.810" not in t.partners("Z95.1"), "Z95.1 / Z95.810 are not Excludes1-related"
    assert "I21.9" not in t.partners("I21.4")
    assert t.partners("K51.90")[0] == "K50.90", t.partners("K51.90")[:3]       # tie-break: unspecified -> unspecified
    assert t.partners("E11.21")[0] == "E08.21", t.partners("E11.21")[:3]       # tie-break: same complication (nephropathy)
    n30 = [p for p in t.partners("N39.0") if p.startswith("N30.")]
    assert n30, "N39.0 names cystitis (N30.-) in its Excludes1"
    print(f"real tabular: ok ({len(t.desc_of)} codes; E11.9 -> {len(t.partners('E11.9'))} partners, N39.0 -> {len(t.partners('N39.0'))})")


if __name__ == "__main__":
    synthetic()
    p = sys.argv[1] if len(sys.argv) > 1 else "data/icd10cm/icd10cm-tabular-2026.xml"
    if Path(p).exists():
        real(p)
    else:
        print(f"real tabular not found at {p}; synthetic tests only")
