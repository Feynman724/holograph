"""Layout rules of the writer that need no data: where long formulas break, what may not start a line,
and how a fraction's numerator and denominator are kept under its bar."""
from types import SimpleNamespace

import numpy as np

from p1.formula import fit_fractions
from p3.write import Doc, doc_formulas, split_rel, split_sep, tokens
from p6.doc import display_rows


def test_statements_break_at_quads_not_inside():
    tok = r"$\dot{q}_i = \frac{\partial H}{\partial p_i}, \qquad \dot{p}_i = -\frac{\partial H}{\partial q_i}, \qquad i = 1, 2, \dots, s .$"
    parts = split_rel(tok)
    assert [p.strip() for p in parts] == [r"$\dot{q}_i = \frac{\partial H}{\partial p_i},$",
                                          r"$\dot{p}_i = -\frac{\partial H}{\partial q_i},$",
                                          r"$i = 1, 2, \dots, s .$"]
    assert parts[0].endswith(" " * 5)              # a \qquad becomes written space


def test_an_implication_starts_the_next_piece():
    parts = split_sep(r"a = 0 \quad \Rightarrow \quad b = 0")
    assert [p for p, _ in parts] == ["a = 0", r"\Rightarrow \quad b = 0"]


def test_nothing_is_cut_inside_braces_or_environments():
    assert split_sep(r"f(x) = \begin{cases} 1 \quad x>0 \\ 0 \end{cases}") is None
    assert split_rel(r"$P(|Z| < 2)$") == [r"$P(|Z| < 2)$"]


def test_later_relations_break_when_there_is_no_separator():
    assert split_rel("$a = b = c$, ") == ["$a = b$ ", "$= c$, "]


def test_align_preserves_a_leading_interval_and_consumes_row_spacing():
    latex = r"\begin{align*}[a,b]&=[0,1]\\[2pt]x&=y\end{align*}"
    assert display_rows(latex) == [("[a,b]", "=[0,1]"), ("x", "=y")]


def test_aligned_position_option_is_separate_from_the_first_expression():
    latex = r"\begin{equation*}\begin{aligned}[t][a,b] &= [0,1] \\ &= I\end{aligned}\end{equation*}"
    assert display_rows(latex) == [("[a,b]", "= [0,1]"), ("", "= I")]


def test_gathered_keeps_intervals_on_both_sides_of_a_spaced_row_break():
    latex = r"\begin{gathered}[a,b]=I\\[2pt][c,d]=J\end{gathered}"
    assert display_rows(latex) == [(None, "[a,b]=I"), (None, "[c,d]=J")]


def test_align_keeps_an_interval_after_whitespace_following_a_row_break():
    latex = r"\begin{align*}a &= 0 \\" + "\n" + r"[c,d] &= J\end{align*}"
    assert display_rows(latex) == [("a", "= 0"), ("[c,d]", "= J")]


def test_align_consumes_spacing_after_a_starred_row_break():
    latex = r"\begin{align*}a &= 0 \\*[2pt][c,d] &= J\end{align*}"
    assert display_rows(latex) == [("a", "= 0"), ("[c,d]", "= J")]


def test_align_keeps_matrix_rows_and_cells_together():
    matrix = r"\begin{pmatrix}a & b \\[1pt] c & d\end{pmatrix}"
    latex = r"\begin{align*}M &= " + matrix + r" \\[2pt] &= N\end{align*}"
    assert display_rows(latex) == [("M", "= " + matrix), ("", "= N")]


def test_alignat_keeps_multiple_alignment_cells_and_continuation_rows():
    latex = r"\begin{alignat}{2}x &= y & z &= w \\ &= q\end{alignat}"
    assert display_rows(latex) == [("x", r"= y \quad z \quad = w"), ("", "= q")]


def test_eqnarray_keeps_its_whitespace_tolerant_row_spacing():
    latex = r"\begin{eqnarray}a &=& 0 \\ [2pt] b &=& 1\end{eqnarray}"
    assert display_rows(latex) == [("a", "= 0"), ("b", "= 1")]


def test_display_and_prefetch_use_the_same_formulas_for_bracketed_rows():
    latex = r"\begin{align*}[a,b]&=[0,1]\\[2pt]&=I\end{align*}"
    formulas = doc_formulas([("math", latex)])
    lines = []

    def write_line(text, indent):
        lines.append((text, indent))
        return []

    page = SimpleNamespace(em=10, math_extent=lambda latex, em: (0, 0, em, 0))
    Doc.display(SimpleNamespace(cur=page, write_line=write_line), latex)

    assert [line for line, _ in lines] == ["$[a,b] =[0,1]$", "$=I$"]
    assert lines[1][1] > lines[0][1]
    assert {"[a,b]", "[a,b] =[0,1]", "=I"}.issubset(formulas)
    assert all("[2pt]" not in formula for formula in formulas)


def test_end_of_proof_square_stays_with_the_last_word():
    assert tokens(r"即得。$\square$")[-1] == r"得。$\square$"
    assert tokens(r"得 $\lambda \in \{0, 1\}$。 $\square$")[-1] == r"$\lambda \in \{0, 1\}$。 $\square$"
    assert tokens("holds. $\\square$")[-1] == "holds. $\\square$"


def test_closing_punctuation_never_starts_a_line():
    assert tokens("解：令")[:2] == ["解：", "令"]


def test_a_too_wide_denominator_is_drawn_under_its_bar():
    rules = [(0.0, -1.0, 100.0, 1.0)]
    den = [np.array([[-10.0, 20.0], [110.0, 20.0]])]          # 120 wide under a 100 bar (squeezed by at most 0.7)
    out = list(den)
    fit_fractions(out, [((0, 1), 0)], rules, em=60.0)
    x = out[0][:, 0]
    assert x.min() >= 0.0 - 1e-6 and x.max() <= 100.0 + 1e-6
    assert x.max() - x.min() <= 0.96 * 100 + 1e-6


def test_a_wide_formula_can_break_at_a_plus_inside_left_right():
    tok = r"$\sum_i a_i \left[ u^T H u + \sum_i b_i \right]$"
    assert split_rel(tok) == [tok]                       # no relation to break at
    parts = split_rel(tok, False, plus_only=True)
    assert len(parts) == 2
    assert parts[0].startswith("$" + r"\sum_i a_i [ u^T H u")
    assert parts[1].startswith("$+ " + r"\sum_i b_i")
