from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree


MATH_NS = "http://www.w3.org/1998/Math/MathML"
MML2OMML_XSL = "/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl"


def mml(body):
    return f'<math xmlns="{MATH_NS}" display="block">{body}</math>'


MATHML_EQUATIONS = {
    "eq01_problem": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mi mathvariant="script">D</mi><mi>s</mi></msub><mo>=</mo><mo>{</mo><msubsup><mrow><mo>(</mo><msub><mi>x</mi><mi>s</mi></msub><mo>,</mo><msub><mi>y</mi><mi>s</mi></msub><mo>)</mo></mrow><mi>i</mi><mrow><msub><mi>N</mi><mi>s</mi></msub></mrow></msubsup><mo>}</mo><mo>,</mo><mspace width="1em"/><msub><mi mathvariant="script">D</mi><mi>t</mi></msub><mo>=</mo><mo>{</mo><msubsup><mi>x</mi><mi>t</mi><msub><mi>N</mi><mi>t</mi></msub></msubsup><mo>}</mo></mtd></mtr>
        <mtr><mtd><msub><mi>G</mi><mi>θ</mi></msub><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>p</mi><mo>(</mo><mi>y</mi><mo>|</mo><mi>x</mi><mo>)</mo><mo>,</mo><mspace width="1em"/><mi>y</mi><mo>∈</mo><mo>{</mo><mtext>sea</mtext><mo>,</mo><mtext>land</mtext><mo>}</mo></mtd></mtr>
      </mtable>"""),
    "eq02_features": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mi>F</mi><mn>1</mn></msub><mo>∈</mo><msup><mi>R</mi><mrow><mfrac><mi>H</mi><mn>4</mn></mfrac><mo>×</mo><mfrac><mi>W</mi><mn>4</mn></mfrac><mo>×</mo><mn>64</mn></mrow></msup><mo>,</mo><mspace width="1em"/><msub><mi>F</mi><mn>2</mn></msub><mo>∈</mo><msup><mi>R</mi><mrow><mfrac><mi>H</mi><mn>8</mn></mfrac><mo>×</mo><mfrac><mi>W</mi><mn>8</mn></mfrac><mo>×</mo><mn>128</mn></mrow></msup></mtd></mtr>
        <mtr><mtd><msub><mi>F</mi><mn>3</mn></msub><mo>∈</mo><msup><mi>R</mi><mrow><mfrac><mi>H</mi><mn>16</mn></mfrac><mo>×</mo><mfrac><mi>W</mi><mn>16</mn></mfrac><mo>×</mo><mn>320</mn></mrow></msup><mo>,</mo><mspace width="1em"/><msub><mi>F</mi><mn>4</mn></msub><mo>∈</mo><msup><mi>R</mi><mrow><mfrac><mi>H</mi><mn>32</mn></mfrac><mo>×</mo><mfrac><mi>W</mi><mn>32</mn></mfrac><mo>×</mo><mn>512</mn></mrow></msup></mtd></mtr>
      </mtable>"""),
    "eq03_topology": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msup><mi>T</mi><mi>l</mi></msup><mo>=</mo><mo>{</mo><msup><mi>B</mi><mi>l</mi></msup><mo>,</mo><msup><mi>D</mi><mi>l</mi></msup><mo>,</mo><msup><mi>O</mi><mi>l</mi></msup><mo>,</mo><msup><mi>A</mi><mi>l</mi></msup><mo>,</mo><msup><mi>R</mi><mi>l</mi></msup><mo>}</mo><mo>,</mo><mspace width="1em"/><mi>O</mi><mo>=</mo><mo>(</mo><mi>sin</mi><mn>2</mn><mi>θ</mi><mo>,</mo><mi>cos</mi><mn>2</mn><mi>θ</mi><mo>)</mo></mtd></mtr>
        <mtr><mtd><msup><mi>m</mi><mtext>sea</mtext></msup><mo>=</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>B</mi><mo>)</mo><mi>σ</mi><mo>(</mo><mo>−</mo><mfrac><mi>D</mi><msub><mi>τ</mi><mi>d</mi></msub></mfrac><mo>)</mo><mo>,</mo><mspace width="0.8em"/><msup><mi>m</mi><mtext>coast</mtext></msup><mo>=</mo><mi>B</mi><mo>,</mo><mspace width="0.8em"/><msup><mi>m</mi><mtext>land</mtext></msup><mo>=</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>B</mi><mo>)</mo><mi>σ</mi><mo>(</mo><mfrac><mi>D</mi><msub><mi>τ</mi><mi>d</mi></msub></mfrac><mo>)</mo></mtd></mtr>
      </mtable>"""),
    "eq04_reliability": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>sem</mtext></msubsup><mo>=</mo><msub><mi>q</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>(</mo><mn>1</mn><mo>−</mo><msub><mi>e</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>)</mo><mo>,</mo><mspace width="1em"/><msub><mi>q</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>=</mo><msub><mi>max</mi><mi>c</mi></msub><msub><mi>p</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>(</mo><mi>c</mi><mo>)</mo></mtd></mtr>
        <mtr><mtd><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>view</mtext></msubsup><mo>=</mo><mi>exp</mi><mo>[</mo><mo>−</mo><mfrac><mrow><mi>JS</mi><mo>(</mo><msubsup><mi>p</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>1</mn></msubsup><mo>,</mo><msubsup><mi>p</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>2</mn></msubsup><mo>)</mo></mrow><msub><mi>τ</mi><mi>v</mi></msub></mfrac><mo>]</mo></mtd></mtr>
        <mtr><mtd><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>str</mtext></msubsup><mo>=</mo><mi>exp</mi><mo>[</mo><mo>−</mo><mfrac><mrow><mo>|</mo><msubsup><mi>B</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>1</mn></msubsup><mo>−</mo><msubsup><mi>B</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>2</mn></msubsup><mo>|</mo></mrow><msub><mi>τ</mi><mi>b</mi></msub></mfrac><mo>−</mo><mfrac><mrow><mn>1</mn><mo>−</mo><msubsup><mi>O</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>1</mn></msubsup><mo>ᵀ</mo><msubsup><mi>O</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mn>2</mn></msubsup></mrow><msub><mi>τ</mi><mi>o</mi></msub></mfrac><mo>]</mo></mtd></mtr>
        <mtr><mtd><msub><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>=</mo><mi>clip</mi><mo>(</mo><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>sem</mtext></msubsup><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>view</mtext></msubsup><msubsup><mi>R</mi><mrow><mi>t</mi><mo>,</mo><mi>i</mi></mrow><mtext>str</mtext></msubsup><mo>,</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>)</mo></mtd></mtr>
      </mtable>"""),
    "eq05_assignment": mml(r"""<msub><mi>ℓ</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>=</mo><mfrac><mrow><msubsup><mi>ϕ</mi><mi>i</mi><mo>ᵀ</mo></msubsup><msub><mi>c</mi><mi>k</mi></msub></mrow><msqrt><mi>d</mi></msqrt></mfrac><mo>−</mo><msub><mi>λ</mi><mi>x</mi></msub><mfrac><msup><mrow><mo>‖</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><msub><mi>μ</mi><mi>k</mi></msub><mo>‖</mo></mrow><mn>2</mn></msup><msubsup><mi>σ</mi><mi>k</mi><mn>2</mn></msubsup></mfrac><mo>+</mo><msub><mi>λ</mi><mi>o</mi></msub><msubsup><mi>O</mi><mi>i</mi><mo>ᵀ</mo></msubsup><msub><mi>O</mi><mi>k</mi></msub><mo>+</mo><mi>log</mi><mo>(</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mi>B</mi><mi>i</mi></msub><mo>+</mo><mi>ε</mi><mo>)</mo>"""),
    "eq06_components": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msubsup><mi>P</mi><mrow><mi>i</mi><mi>j</mi></mrow><mtext>same</mtext></msubsup><mo>=</mo><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><msub><mi>K</mi><mtext>max</mtext></msub></munderover><msub><mi>A</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msub><mi>A</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub></mtd></mtr>
        <mtr><mtd><msub><mi>C</mi><mrow><mi>k</mi><mo>,</mo><mi>z</mi></mrow></msub><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>i</mi></msub><msub><mi>A</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msubsup><mi>m</mi><mi>i</mi><mi>z</mi></msubsup><msub><mi>R</mi><mi>i</mi></msub><mi>ψ</mi><mo>(</mo><msub><mi>F</mi><mi>i</mi></msub><mo>)</mo></mrow><mrow><msub><mo>∑</mo><mi>i</mi></msub><msub><mi>A</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msubsup><mi>m</mi><mi>i</mi><mi>z</mi></msubsup><msub><mi>R</mi><mi>i</mi></msub><mo>+</mo><mi>ε</mi></mrow></mfrac><mo>,</mo><mspace width="1em"/><mi>z</mi><mo>∈</mo><mo>{</mo><mtext>sea</mtext><mo>,</mo><mtext>coast</mtext><mo>,</mo><mtext>land</mtext><mo>}</mo></mtd></mtr>
      </mtable>"""),
    "eq07_sequence_mask": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mi>S</mi><mi>l</mi></msub><mo>=</mo><mi>Flatten</mi><mo>(</mo><msub><mi>F</mi><mi>l</mi></msub><mo>)</mo><mo>∈</mo><msup><mi>R</mi><mrow><msub><mi>N</mi><mi>l</mi></msub><mo>×</mo><msub><mi>C</mi><mi>l</mi></msub></mrow></msup><mo>,</mo><mspace width="1em"/><msub><mi>N</mi><mi>l</mi></msub><mo>=</mo><msub><mi>H</mi><mi>l</mi></msub><msub><mi>W</mi><mi>l</mi></msub></mtd></mtr>
        <mtr><mtd><msub><mi>M</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi><mi>i</mi></mrow></msub><mo>=</mo><mo>{</mo><mtable columnalign="left"><mtr><mtd><mi>log</mi><mo>(</mo><msub><mi>A</mi><mrow><mi>l</mi><mo>,</mo><mi>i</mi><mi>k</mi></mrow></msub><msub><mi>B</mi><mrow><mi>l</mi><mo>,</mo><mi>i</mi></mrow></msub><msub><mi>R</mi><mrow><mi>l</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>+</mo><mi>ε</mi><mo>)</mo><mo>−</mo><msub><mi>λ</mi><mi>r</mi></msub><msup><mrow><mo>‖</mo><msub><mi>x</mi><mrow><mi>l</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>−</mo><msub><mi>μ</mi><mrow><mi>l</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>‖</mo></mrow><mn>2</mn></msup><mo>,</mo><mspace width="0.6em"/><mi>i</mi><mo>∈</mo><msub><mi mathvariant="script">N</mi><mi>r</mi></msub><mo>(</mo><mi>k</mi><mo>)</mo></mtd></mtr><mtr><mtd><mo>−∞</mo><mo>,</mo><mspace width="0.6em"/><mi>i</mi><mo>∉</mo><msub><mi mathvariant="script">N</mi><mi>r</mi></msub><mo>(</mo><mi>k</mi><mo>)</mo></mtd></mtr></mtable></mtd></mtr>
      </mtable>"""),
    "eq08_tsa": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mover><mi>C</mi><mo>^</mo></mover><mi>l</mi></msub><mo>=</mo><msub><mi>C</mi><mi>l</mi></msub><mo>+</mo><mi>Attn</mi><mo>(</mo><msub><mi>W</mi><mi>q</mi></msub><msub><mi>C</mi><mi>l</mi></msub><mo>,</mo><msub><mi>W</mi><mi>k</mi></msub><msub><mi>S</mi><mi>l</mi></msub><mo>,</mo><msub><mi>W</mi><mi>v</mi></msub><msub><mi>S</mi><mi>l</mi></msub><mo>;</mo><msub><mi>M</mi><mi>l</mi></msub><mo>)</mo></mtd></mtr>
        <mtr><mtd><msub><mover><mi>S</mi><mo>~</mo></mover><mi>l</mi></msub><mo>=</mo><msub><mi>S</mi><mi>l</mi></msub><mo>+</mo><msub><mi>γ</mi><mi>l</mi></msub><mo>(</mo><msub><mi>A</mi><mi>l</mi></msub><msub><mover><mi>C</mi><mo>^</mo></mover><mi>l</mi></msub><mo>)</mo><mo>,</mo><mspace width="1em"/><msub><mover><mi>F</mi><mo>~</mo></mover><mi>l</mi></msub><mo>=</mo><mi>Reshape</mi><mo>(</mo><msub><mover><mi>S</mi><mo>~</mo></mover><mi>l</mi></msub><mo>)</mo></mtd></mtr>
        <mtr><mtd><msub><mi>γ</mi><mi>l</mi></msub><mo>=</mo><msub><mi>γ</mi><mtext>max</mtext></msub><mi>tanh</mi><mo>(</mo><msub><mover><mi>γ</mi><mo>^</mo></mover><mi>l</mi></msub><mo>)</mo><mo>,</mo><mspace width="1em"/><msub><mover><mi>γ</mi><mo>^</mo></mover><mi>l</mi></msub><msub><mo>|</mo><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow></msub><mo>=</mo><mn>0</mn></mtd></mtr>
      </mtable>"""),
    "eq09_prototype": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msubsup><mi>P</mi><mrow><mi>d</mi><mo>,</mo><mi>l</mi></mrow><mi>z</mi></msubsup><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>i</mi></msub><msubsup><mi>m</mi><mrow><mi>d</mi><mo>,</mo><mi>i</mi></mrow><mi>z</mi></msubsup><msub><mi>R</mi><mrow><mi>d</mi><mo>,</mo><mi>i</mi></mrow></msub><msub><mover><mi>S</mi><mo>~</mo></mover><mrow><mi>d</mi><mo>,</mo><mi>l</mi><mo>,</mo><mi>i</mi></mrow></msub></mrow><mrow><msub><mo>∑</mo><mi>i</mi></msub><msubsup><mi>m</mi><mrow><mi>d</mi><mo>,</mo><mi>i</mi></mrow><mi>z</mi></msubsup><msub><mi>R</mi><mrow><mi>d</mi><mo>,</mo><mi>i</mi></mrow></msub><mo>+</mo><mi>ε</mi></mrow></mfrac></mtd></mtr>
        <mtr><mtd><msub><mi mathvariant="script">L</mi><mtext>proto</mtext></msub><mo>=</mo><msub><mo>∑</mo><mrow><mi>l</mi><mo>,</mo><mi>z</mi></mrow></msub><mo>[</mo><mn>1</mn><mo>−</mo><mi>cos</mi><mo>(</mo><msubsup><mi>P</mi><mrow><mi>s</mi><mo>,</mo><mi>l</mi></mrow><mi>z</mi></msubsup><mo>,</mo><mi>sg</mi><mo>(</mo><msubsup><mi>P</mi><mrow><mi>t</mi><mo>,</mo><mi>l</mi></mrow><mi>z</mi></msubsup><mo>)</mo><mo>)</mo><mo>]</mo></mtd></mtr>
      </mtable>"""),
    "eq10_refinement": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mi>G</mi><mi>R</mi></msub><mo>=</mo><mi>σ</mi><mo>(</mo><msub><mi>Conv</mi><mrow><mn>3</mn><mo>×</mo><mn>3</mn></mrow></msub><mo>[</mo><msub><mi>F</mi><mi>D</mi></msub><mo>∥</mo><msub><mi>F</mi><mi>S</mi></msub><mo>∥</mo><mi>B</mi><mo>∥</mo><mi>D</mi><mo>∥</mo><mi>R</mi><mo>]</mo><mo>)</mo></mtd></mtr>
        <mtr><mtd><mi>Δ</mi><msub><mi>F</mi><mi>R</mi></msub><mo>=</mo><msub><mi>G</mi><mi>R</mi></msub><mo>⊙</mo><mo>(</mo><msub><mi>F</mi><mi>S</mi></msub><mo>−</mo><mi>Proj</mi><mo>(</mo><msub><mi>F</mi><mi>D</mi></msub><mo>)</mo><mo>)</mo></mtd></mtr>
        <mtr><mtd><msub><mi>F</mi><mi>R</mi></msub><mo>=</mo><msub><mi>F</mi><mi>D</mi></msub><mo>+</mo><msub><mi>η</mi><mi>R</mi></msub><mi>Δ</mi><msub><mi>F</mi><mi>R</mi></msub><mo>,</mo><mspace width="0.8em"/><msub><mi>η</mi><mi>R</mi></msub><mo>=</mo><msub><mi>η</mi><mtext>max</mtext></msub><mi>tanh</mi><mo>(</mo><msub><mover><mi>η</mi><mo>^</mo></mover><mi>R</mi></msub><mo>)</mo><mo>,</mo><mspace width="0.8em"/><msub><mover><mi>η</mi><mo>^</mo></mover><mi>R</mi></msub><msub><mo>|</mo><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow></msub><mo>=</mo><mn>0</mn></mtd></mtr>
      </mtable>"""),
    "eq11_ema": mml(r"""<mover><mi>θ</mi><mo>¯</mo></mover><mo>←</mo><mi>α</mi><mover><mi>θ</mi><mo>¯</mo></mover><mo>+</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>α</mi><mo>)</mo><mi>θ</mi>"""),
    "eq12_total_loss": mml(r"""<mi mathvariant="script">L</mi><mo>=</mo><msub><mi mathvariant="script">L</mi><mtext>sup</mtext></msub><mo>+</mo><msub><mi>λ</mi><mi>u</mi></msub><msub><mi mathvariant="script">L</mi><mtext>uda</mtext></msub><mo>+</mo><msub><mi>λ</mi><mi>t</mi></msub><msub><mi mathvariant="script">L</mi><mtext>topo</mtext></msub><mo>+</mo><msub><mi>λ</mi><mi>a</mi></msub><msub><mi mathvariant="script">L</mi><mtext>align</mtext></msub>"""),
    "eq13_losses": mml(r"""
      <mtable columnalign="left">
        <mtr><mtd><msub><mi mathvariant="script">L</mi><mtext>sup</mtext></msub><mo>=</mo><msubsup><mi mathvariant="script">L</mi><mtext>CE</mtext><mi>s</mi></msubsup><mo>+</mo><msubsup><mi mathvariant="script">L</mi><mtext>Dice</mtext><mi>s</mi></msubsup></mtd></mtr>
        <mtr><mtd><msub><mi mathvariant="script">L</mi><mtext>topo</mtext></msub><mo>=</mo><msubsup><mi mathvariant="script">L</mi><mtext>boundary</mtext><mi>s</mi></msubsup><mo>+</mo><msub><mi>λ</mi><mi>d</mi></msub><msubsup><mi mathvariant="script">L</mi><mtext>distance</mtext><mi>s</mi></msubsup><mo>+</mo><msub><mi>λ</mi><mi>p</mi></msub><msubsup><mi mathvariant="script">L</mi><mtext>pair</mtext><mi>s</mi></msubsup><mo>+</mo><msub><mi>λ</mi><mi>c</mi></msub><msubsup><mi mathvariant="script">L</mi><mtext>component-cons</mtext><mi>t</mi></msubsup></mtd></mtr>
        <mtr><mtd><msub><mi mathvariant="script">L</mi><mtext>align</mtext></msub><mo>=</mo><msubsup><mi mathvariant="script">L</mi><mtext>proto</mtext><mrow><mi>s</mi><mo>↔</mo><mi>t</mi></mrow></msubsup><mo>+</mo><msub><mi>λ</mi><mtext>ts</mtext></msub><msubsup><mi mathvariant="script">L</mi><mtext>token-cons</mtext><mi>t</mi></msubsup></mtd></mtr>
      </mtable>"""),
}


def set_run_font(run, east_asia="宋体", latin="Times New Roman", size=10.5, bold=False):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)


def ensure_style(doc, name, kind, size, east_asia, latin="Times New Roman", bold=False,
                 alignment=None, before=0, after=0, line=1.5, first_indent=False):
    styles = doc.styles
    style = styles[name] if name in styles else styles.add_style(name, kind)
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)
    pf = style.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if alignment is not None:
        pf.alignment = alignment
    if first_indent:
        pf.first_line_indent = Pt(size * 2)
    return style


def set_keep(paragraph, keep_next=False, keep_lines=True):
    ppr = paragraph._p.get_or_add_pPr()
    if keep_next:
        ppr.append(OxmlElement("w:keepNext"))
    if keep_lines:
        ppr.append(OxmlElement("w:keepLines"))


def set_repeat_table_header(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def set_cell_shading(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100):
    tc = cell._tc
    tcpr = tc.get_or_add_tcPr()
    tc_mar = tcpr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tcpr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="D9D9D9", size="6"):
    tblpr = table._tbl.tblPr
    borders = tblpr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblpr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), size)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)


def remove_table_borders(table):
    tblpr = table._tbl.tblPr
    borders = tblpr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblpr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "nil")


def set_cell_width(cell, inches):
    tcpr = cell._tc.get_or_add_tcPr()
    tcw = tcpr.find(qn("w:tcW"))
    if tcw is None:
        tcw = OxmlElement("w:tcW")
        tcpr.append(tcw)
    tcw.set(qn("w:w"), str(int(inches * 1440)))
    tcw.set(qn("w:type"), "dxa")


def set_table_column_widths(table, widths):
    """Set both table grid and cell widths so Word and LibreOffice agree."""
    grid = table._tbl.tblGrid
    for grid_col, width in zip(grid.gridCol_lst, widths):
        grid_col.set(qn("w:w"), str(int(width * 1440)))
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = Inches(width)
            set_cell_width(row.cells[idx], width)


def format_body_paragraph(paragraph, style_name="论文正文"):
    paragraph.style = style_name
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.widow_control = True
    for run in paragraph.runs:
        set_run_font(run)
    return paragraph


def add_body(anchor, text):
    p = anchor.insert_paragraph_before(text)
    return format_body_paragraph(p)


def add_heading(anchor, text, level):
    style = {1: "论文一级标题", 2: "论文二级标题", 3: "论文三级标题"}[level]
    p = anchor.insert_paragraph_before(text)
    p.style = style
    set_keep(p, keep_next=True)
    return p


def move_table_before(table, anchor):
    anchor._p.addprevious(table._tbl)


def add_caption(anchor, text, style="论文图题"):
    p = anchor.insert_paragraph_before(text)
    p.style = style
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_keep(p, keep_next=False)
    return p


def add_comparison_table(doc, anchor, rows, widths):
    add_caption(anchor, "表3-1 三篇同场景研究的可借鉴部分与适用边界", "论文表题")
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for r, values in enumerate(rows):
        for c, value in enumerate(values):
            cell = table.cell(r, c)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_width(cell, widths[c])
            set_cell_margins(cell)
            if r == 0:
                set_cell_shading(cell, "1F4E78")
            elif r % 2 == 0:
                set_cell_shading(cell, "EAF2F8")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(value)
            set_run_font(run, size=9, bold=(r == 0))
            if r == 0:
                run.font.color.rgb = RGBColor(255, 255, 255)
    move_table_before(table, anchor)


def add_training_table(doc, anchor, rows, widths):
    add_caption(anchor, "表3-2 CoastTSA-Net分阶段训练安排", "论文表题")
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for r, values in enumerate(rows):
        for c, value in enumerate(values):
            cell = table.cell(r, c)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_width(cell, widths[c])
            set_cell_margins(cell)
            if r == 0:
                set_cell_shading(cell, "44546A")
            elif r % 2 == 0:
                set_cell_shading(cell, "F2F2F2")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c in (0, 1) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(value)
            set_run_font(run, size=9, bold=(r == 0))
            if r == 0:
                run.font.color.rgb = RGBColor(255, 255, 255)
    move_table_before(table, anchor)


def mathml_to_omml(mathml_text):
    transform = etree.XSLT(etree.parse(MML2OMML_XSL))
    math_root = etree.fromstring(mathml_text.encode("utf-8"))
    result = transform(math_root)
    return etree.fromstring(etree.tostring(result.getroot()))


def add_equation(doc, anchor, equation_id, number, content_width):
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    widths = [content_width - 0.62, 0.62]
    set_table_column_widths(table, widths)
    for c, width in enumerate(widths):
        set_cell_width(table.cell(0, c), width)
        set_cell_margins(table.cell(0, c), top=35, bottom=35, start=20, end=20)
        table.cell(0, c).vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    middle = table.cell(0, 0).paragraphs[0]
    middle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    middle.paragraph_format.space_before = Pt(0)
    middle.paragraph_format.space_after = Pt(0)
    middle._p.append(mathml_to_omml(MATHML_EQUATIONS[equation_id]))
    right = table.cell(0, 1).paragraphs[0]
    right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rr = right.add_run(f"（{number}）")
    set_run_font(rr, size=10.5)
    move_table_before(table, anchor)


def add_figure(anchor, image_path, width, caption):
    p = anchor.insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    set_keep(p, keep_next=True)
    run = p.add_run()
    pic = run.add_picture(str(image_path), width=Inches(width))
    pic._inline.docPr.set("descr", "CACR-CA组件关系交叉注意力流程示意图")
    add_caption(anchor, caption)


def delete_between(start_paragraph, end_paragraph):
    body = start_paragraph._p.getparent()
    siblings = list(body)
    start_idx = siblings.index(start_paragraph._p)
    end_idx = siblings.index(end_paragraph._p)
    for el in siblings[start_idx + 1:end_idx]:
        body.remove(el)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--cacr-figure", required=True)
    args = parser.parse_args()

    doc = Document(args.input)
    ensure_style(doc, "论文正文", WD_STYLE_TYPE.PARAGRAPH, 10.5, "宋体", first_indent=True, after=0, line=1.5)
    ensure_style(doc, "论文一级标题", WD_STYLE_TYPE.PARAGRAPH, 16, "黑体", bold=True,
                 alignment=WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12, line=1.25)
    ensure_style(doc, "论文二级标题", WD_STYLE_TYPE.PARAGRAPH, 14, "黑体", bold=True,
                 alignment=WD_ALIGN_PARAGRAPH.LEFT, before=10, after=6, line=1.25)
    ensure_style(doc, "论文三级标题", WD_STYLE_TYPE.PARAGRAPH, 12, "黑体", bold=True,
                 alignment=WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4, line=1.25)
    ensure_style(doc, "论文图题", WD_STYLE_TYPE.PARAGRAPH, 10.5, "宋体",
                 alignment=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=8, line=1.15)
    ensure_style(doc, "论文表题", WD_STYLE_TYPE.PARAGRAPH, 10.5, "宋体",
                 alignment=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=4, line=1.15)

    paras = doc.paragraphs
    abstract_heading = next(p for p in paras if p.text.strip() == "摘要：")
    abstract_idx = paras.index(abstract_heading)
    abstract_para = paras[abstract_idx + 1]
    abstract_para.text = (
        "云层遮挡会同时改变可见光外观、削弱局部边缘，并产生与真实海岸相似的伪边界，使晴空源域训练的模型在真实含云目标域出现区域误判、岸线偏移和局部断裂。"
        "针对源域有标注、目标域无标注且两域空间不重叠的设定，本文提出拓扑-长序列对齐网络CoastTSA-Net。该方法以MiT-B2和UPerNet构成稳定的分层编码-解码基线，"
        "由指数滑动平均教师在目标域产生停止梯度的伪标签与伪拓扑状态；可靠海岸拓扑表示联合建模岸线概率、带符号距离、无方向岸线朝向、软组件分配和目标可靠性。"
        "在此基础上，Topology-Sequence Alignment以海岸组件token为查询，在可靠性与局部支持域约束下读取F2/F3长序列语义，再通过零初始化的有界残差回写空间token。"
        "CACR-CA v2进一步在同一海岸组件内部组织海-岸-陆关系，并以置换不变的局部连通监督抑制无关岛屿、云斑与远距离岸段之间的错误传播。"
        "跨域训练仅对齐可靠的海、岸、陆条件原型，不建立源/目标像素对应；解码端通过可靠语义-空间残差恢复岸线细节。当前稿件将上述设计作为待验证的方法假设，后续通过区域、边界和拓扑指标及递进消融检验各模块的独立作用与组合关系。"
    )
    format_body_paragraph(abstract_para)
    abstract_para.paragraph_format.first_line_indent = Pt(0)

    paras = doc.paragraphs
    method_heading = next(p for p in paras if p.text.strip() == "三、研究方法")
    experiment_heading = next(p for p in paras if p.text.strip() == "四、实验设置")
    delete_between(method_heading, experiment_heading)
    method_heading.style = "论文一级标题"
    method_heading.paragraph_format.page_break_before = True
    experiment_heading.style = "论文一级标题"
    experiment_heading.paragraph_format.page_break_before = True

    anchor = experiment_heading
    content_width = (doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin) / 914400
    add_heading(anchor, "3.1 问题定义与设计目标", 2)
    add_body(anchor, "给定有标注的清晰源域和无标注的真实含云目标域，两域在地理空间上互不重叠，训练阶段不能假设像素、对象或岸线存在一一对应关系。模型仍执行海洋与陆地二分类，云层被视为观测不完整和域偏移的来源，而不是第三个语义类别。该设定写为式（1）。")
    add_equation(doc, anchor, "eq01_problem", 1, content_width)
    add_body(anchor, "研究目标不只要求提高目标域的区域分类精度，还需同时约束岸线位置、局部连通关系和长距离上下文利用。由此，方法设计遵循三个边界：跨域适应只比较结构条件统计，不建立地理对应；目标域伪监督必须先经过可靠性筛选；新增结构分支通过零初始化残差接入，关闭后严格退化为同一基线。")

    add_heading(anchor, "3.2 同场景研究的借鉴边界", 2)
    add_body(anchor, "三篇同场景材料提供了互补的设计经验，但其数据条件与本文并不等价。CMA-Net和TransUNet-PCASAB属于单域有监督分割，ECPNet依赖配准的光学与SAR双模态输入；本文处理的是单光学、跨空间区域的无监督域适应。因此，本文仅迁移可验证的设计原则，不直接复制其模块或实验结论。")
    rows = [
        ["来源", "可借鉴部分", "不直接迁移", "本文落点"],
        ["CMA-Net", "编码端抗干扰、解码端边界重建的职责分工", "CMA-Conv与DenseASPP/DAC整体叠加", "保持MiT/UPerNet，明确浅层可靠残差细化"],
        ["ECPNet", "边界先验限制交互；可靠信息先筛选再融合", "EDAM跨模态变形、双分支融合与跨模态MMD", "拓扑注意掩膜与目标可靠性分解"],
        ["TransUNet-PCASAB", "模块插入位置服从信息问题；零初始化残差；语义空间对齐", "高分辨率全局PAM/CAM与完整SAB堆叠", "TSA与细化头零初始化，可靠浅层细节写回"],
    ]
    add_comparison_table(doc, anchor, rows, [0.9, 1.65, 1.65, 1.57])
    add_body(anchor, "据此，CoastTSA-Net不再引入新的全局注意力、空洞金字塔或光学-SAR融合支路，而是完善已有可靠性、受限交互和解码细化公式。这样的改动保持了方法主线的可归因性，也使每项设计都能由独立消融证伪。")

    add_heading(anchor, "3.3 总体架构与分层特征", 2)
    add_body(anchor, "CoastTSA-Net由共享学生网络、指数滑动平均教师、可靠海岸拓扑tokenizer、Topology-Sequence Alignment、CACR-CA v2和拓扑条件跨域原型对齐组成。学生网络以MiT-B2为编码器，以UPerNet为解码器；浅层海岸细节通路只向拓扑tokenizer和最终细化头提供下采样前的局部信息。教师接收目标域弱增强图像，学生接收强增强并执行块遮挡的目标图像。教师产生的伪标签、伪拓扑与原型均停止梯度。")
    add_body(anchor, "MiT-B2输出四级分层特征，其分辨率与通道数见式（2）。TSA仅插入F2和F3：F1分辨率高但易响应云边缘和亮度纹理，F4已降至1/32，细岸、小岛与河口关系可能被压缩。F2/F3同时保留空间定位与跨区域语义，是拓扑与长序列交互的折中位置。")
    add_equation(doc, anchor, "eq02_features", 2, content_width)
    add_body(anchor, "UPerNet先在F4上通过PPM汇聚全局至局部上下文，再以FPN自顶向下融合四级特征。CACR-CA v2只作用于1/8解码层，最终细化头在1/4尺度补回可靠的浅层岸线细节。各模块沿编码、拓扑交互、条件对齐和解码细化顺序单向连接，本轮学生预测不反向改写本轮教师伪状态。")

    add_heading(anchor, "3.4 可靠海岸拓扑表示", 2)
    add_heading(anchor, "3.4.1 拓扑状态与海岸分区", 3)
    add_body(anchor, "在尺度l上，拓扑状态由软岸线概率B、截断归一化的带符号距离D、无方向岸线朝向O、像素到组件槽的软分配A以及可靠性R构成。源域B、D和O由真值标签派生；目标域由EMA教师的弱视图预测生成，并在送入学生结构分支前停止梯度。为避免把海洋内部与陆地内部混入同一非海岸统计，本文依据D与B构造互补的海、岸、陆软分区。")
    add_equation(doc, anchor, "eq03_topology", 3, content_width)

    add_heading(anchor, "3.4.2 目标可靠性分解", 3)
    add_body(anchor, "目标可靠性不是单一最大概率，而是语义可靠性、弱视图一致性与结构一致性的乘积。语义项抑制高熵预测，视图项抑制对轻微扰动敏感的位置，结构项比较两个弱视图中的岸线概率与无方向朝向。具体定义见式（4）。")
    add_equation(doc, anchor, "eq04_reliability", 4, content_width)
    add_body(anchor, "岸线带采用比海洋与陆地内部更严格的可靠性阈值。若某一结构区的可靠质量不足，则该区在当前批次中跳过伪标签、组件一致性和原型更新，而不是降低阈值强行纳入。若数据提供可信云掩膜，可将其作为额外权重进行消融，但主方法不依赖手工亮度阈值或外部云检测器。")

    add_heading(anchor, "3.5 CACR-CA v2可靠组件关系建模", 2)
    add_heading(anchor, "3.5.1 自适应组件与void槽", 3)
    add_body(anchor, "CACR-CA v2保留最大组件数Kmax作为计算上限，并新增void槽吸收海陆内部、非岸线纹理和低可靠云区。岸线像素到候选组件的分配同时考虑特征相似度、空间紧致性、岸线方向和可靠边界支持，见式（5）。有效组件数由样本决定，不再要求所有槽激活或面积相等。")
    add_equation(doc, anchor, "eq05_assignment", 5, content_width)
    add_heading(anchor, "3.5.2 置换不变监督与关系token", 3)
    add_body(anchor, "固定监督组件编号会产生槽置换歧义，因此源域只监督相邻像素是否属于同一局部组件。随后，每个有效组件分别聚合海侧、岸线和陆侧token；目标域只在教师可靠岸线带上约束学生与教师的组件一致性。")
    add_equation(doc, anchor, "eq06_components", 6, content_width)
    add_body(anchor, "关系传播仅发生在同一组件的海-岸-陆token之间，以及空间相邻且方向连续的岸线token之间。远距离岛屿、无关陆块和低可靠云斑不得交换组件信息。这一限制把注意力关系转化为可检查的局部空间结构，而不把注意力权重本身误称为拓扑保持。")
    add_figure(anchor, Path(args.cacr_figure), min(content_width, 5.75), "图3-1 CACR-CA组件关系交叉注意力与可靠性门控写回流程")

    add_heading(anchor, "3.6 Topology-Sequence Alignment", 2)
    add_heading(anchor, "3.6.1 受限拓扑读取", 3)
    add_body(anchor, "对F2和F3展平空间维度得到原生分层序列。拓扑组件token作为查询，序列token作为键和值。注意力掩膜联合软组件支持、岸线概率、目标可靠性和局部空间邻域；组件支持域外的位置被设为负无穷，低可靠云区也不能仅凭外观相似获得高权重。")
    add_equation(doc, anchor, "eq07_sequence_mask", 7, content_width)
    add_heading(anchor, "3.6.2 拓扑语义回写与零初始化", 3)
    add_body(anchor, "读取后的拓扑token通过像素-组件分配写回原空间序列。门控参数由零开始学习，并通过双曲正切限制幅度；因此训练初期TSA严格等价于原MiT-B2，训练过程中也不会让不成熟的伪拓扑覆盖预训练表示。")
    add_equation(doc, anchor, "eq08_tsa", 8, content_width)
    add_body(anchor, "该过程遵循“拓扑选择序列上下文、序列丰富拓扑token、拓扑在局部支持域写回”的闭环。其复杂度约为O(KNl)，避免了高分辨率全局位置注意的N_l平方开销。固定门控为零即可在同一骨干与训练协议下关闭TSA，为模块归因提供直接对照。")

    add_heading(anchor, "3.7 拓扑条件跨域原型对齐", 2)
    add_body(anchor, "源域和目标域空间不重叠，本文不建立像素、场景或岸线的一一对应，而是在每个尺度分别计算海、岸、陆结构条件原型。目标原型由EMA记忆更新并停止梯度；当某一结构区的可靠质量不足时，该原型跳过当前批次更新。")
    add_equation(doc, anchor, "eq09_prototype", 9, content_width)
    add_body(anchor, "式（9）约束的是条件分布P(F|sea/coast/land)，而不是无条件特征分布P(F)。它减少了将真实岸线、云边缘、海洋内部和陆地内部混合拉近所导致的负迁移。其有效性需通过与全局源-目标对齐的等预算对照验证。")

    add_heading(anchor, "3.8 解码与可靠语义-空间岸线细化", 2)
    add_body(anchor, "UPerNet完成多尺度汇聚后得到1/4解码语义F_D。浅层特征F_S保留位置与纹理，但也最容易响应亮云、碎云和波浪，因此不能无条件写入。本文以解码语义、浅层特征、岸线概率、距离场和可靠性共同生成门控，只在可靠岸线邻域补回空间细节。")
    add_equation(doc, anchor, "eq10_refinement", 10, content_width)
    add_body(anchor, "细化残差的门控系数同样从零开始并保持有界，使训练初期F_R等于F_D。该设计吸收了CMA-Net的解码边界恢复和TransUNet-PCASAB的语义-空间对齐思想，但不新增与UPerNet重复的多尺度注意力模块。细化头不执行新的全局域对齐，也不重新生成组件。")

    add_heading(anchor, "3.9 教师-学生训练与总体优化", 2)
    add_heading(anchor, "3.9.1 EMA教师与目标遮挡一致性", 3)
    add_body(anchor, "学生参数记为θ，教师参数记为θ的指数滑动平均，更新规则见式（11）。教师输入弱增强的完整目标图像，学生输入强增强并执行块遮挡的目标图像。高可靠位置参与伪标签与条件原型对齐，低可靠云区不产生硬梯度；随机遮挡促使分层长序列利用周围岸线形态和大范围上下文完成推断。")
    add_equation(doc, anchor, "eq11_ema", 11, content_width)
    add_heading(anchor, "3.9.2 总体损失", 3)
    add_body(anchor, "总目标被组织为源域监督、目标域一致性、拓扑组件和结构对齐四组损失，避免把多个相近正则项分散成难以解释的权重。")
    add_equation(doc, anchor, "eq12_total_loss", 12, content_width)
    add_body(anchor, "源域监督采用交叉熵与Dice损失；拓扑损失包含边界、距离、局部同组件监督和目标组件一致性；对齐损失由跨域条件原型与目标token一致性组成。")
    add_equation(doc, anchor, "eq13_losses", 13, content_width)
    add_body(anchor, "目标域一致性损失以R对每个像素加权，并以有效可靠质量归一化。第一轮实验只搜索λ_u、λ_t和λ_a三组权重。同一次实验中只改变一组权重；若拓扑监督未改善Boundary F1、岸线距离或归一化拓扑误差，则不能仅凭mIoU保留该模块。")

    add_heading(anchor, "3.10 训练阶段与推理路径", 2)
    add_body(anchor, "训练采用由易到难的课程式启用顺序。先建立稳定的海陆语义与教师，再形成可解释的局部组件，随后开启F2/F3的拓扑-序列交互，最后加入结构条件跨域原型。所有配置使用相同最大训练步数、学习率日程、验证频率和模型选择规则。")
    training_rows = [
        ["阶段", "训练区间", "启用内容", "目的"],
        ["A", "0%-20%", "源域监督、EMA、目标遮挡一致性", "建立稳定语义与教师"],
        ["B", "20%-40%", "源域拓扑头、pair loss、CACR残差缓慢开启", "形成有空间含义的组件"],
        ["C", "40%-70%", "F2/F3 TSA、目标token一致性", "稳定拓扑与长序列交互"],
        ["D", "70%-100%", "海-岸-陆原型对齐、联合微调", "在可靠结构区缩小域差异"],
    ]
    add_training_table(doc, anchor, training_rows, [0.55, 0.85, 2.75, 1.62])
    add_body(anchor, "推理阶段只保留学生网络、拓扑tokenizer、TSA、CACR-CA v2和细化头；EMA教师、伪标签生成、跨域原型记忆及所有训练损失均被移除。完整模型的保留条件是：各核心模块在至少三个随机种子上改善其对应指标，完整组合不低于最佳单模块，且参数量或推理开销相对UDA基线的增幅不超过预设上限。")

    # Keep the pre-existing experiment shell, but make its ablation labels
    # consistent with the newly inserted CoastTSA-Net method chapter.
    experiment_label_updates = {
        "FD_GLGAN+CRSI": "UDA基线+可靠拓扑",
        "FD_GLGAN+TD-FBDA": "+ TSA",
        "FD_GLGAN+CACR-CA": "+ CACR-CA v2",
        "ATSTRA-Coast": "CoastTSA-Net（完整）",
    }
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                old = cell.text.strip()
                if old in experiment_label_updates:
                    cell.text = experiment_label_updates[old]
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        set_run_font(run, size=9)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
