#!/usr/bin/env python3
"""Build publication-ready SVG diagrams for CoastTSA-Net.

The drawings use only SVG primitives so they remain editable in Illustrator,
Inkscape, PowerPoint, and browser-based vector editors.
"""

from __future__ import annotations

from html import escape
from pathlib import Path


OUT = Path("work_products/coasttsa_figures")


COLORS = {
    "ink": "#17324D",
    "muted": "#52677D",
    "line": "#31546F",
    "blue": "#0077BB",
    "blue_bg": "#EAF5FB",
    "cyan": "#33BBEE",
    "cyan_bg": "#E9FAFD",
    "teal": "#009988",
    "teal_bg": "#E9F8F4",
    "orange": "#EE7733",
    "orange_bg": "#FFF3EA",
    "red": "#CC3311",
    "red_bg": "#FDEEEA",
    "magenta": "#AA4499",
    "magenta_bg": "#F8EDF6",
    "yellow": "#E6AA00",
    "yellow_bg": "#FFF8DE",
    "gray": "#778899",
    "gray_bg": "#F4F7F9",
    "white": "#FFFFFF",
}


def svg_start(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f"<title id=\"title\">{escape(title)}</title>",
        "<desc id=\"desc\">Publication diagram for CoastTSA-Net.</desc>",
        "<defs>",
        '<marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="strokeWidth">'
        f'<path d="M0,0 L9,4.5 L0,9 z" fill="{COLORS["line"]}"/></marker>',
        '<marker id="arrow-blue" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="strokeWidth">'
        f'<path d="M0,0 L9,4.5 L0,9 z" fill="{COLORS["blue"]}"/></marker>',
        '<marker id="arrow-orange" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="strokeWidth">'
        f'<path d="M0,0 L9,4.5 L0,9 z" fill="{COLORS["orange"]}"/></marker>',
        '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#17324D" flood-opacity="0.12"/></filter>',
        "<style>",
        ".t{font-family:Arial,Helvetica,sans-serif;fill:#17324D}",
        ".title{font-size:27px;font-weight:700}",
        ".subtitle{font-size:15px;fill:#52677D}",
        ".h{font-size:16px;font-weight:700}",
        ".b{font-size:13px}",
        ".s{font-size:11.5px;fill:#52677D}",
        ".tiny{font-size:10.5px;fill:#52677D}",
        ".eq{font-family:'Times New Roman',serif;font-size:14px;font-style:italic;fill:#17324D}",
        ".panel{stroke:#91A6B8;stroke-width:1.4;rx:14;ry:14}",
        ".node{stroke:#31546F;stroke-width:1.5;rx:10;ry:10;filter:url(#shadow)}",
        ".flow{fill:none;stroke:#31546F;stroke-width:2;marker-end:url(#arrow)}",
        ".train{fill:none;stroke:#EE7733;stroke-width:2;stroke-dasharray:7 5;marker-end:url(#arrow-orange)}",
        ".aux{fill:none;stroke:#0077BB;stroke-width:1.8;stroke-dasharray:6 5;marker-end:url(#arrow-blue)}",
        ".thin{fill:none;stroke:#31546F;stroke-width:1.35;marker-end:url(#arrow)}",
        "</style>",
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
    ]


def text(lines: list[str], x: float, y: float, cls: str = "b", anchor: str = "middle",
         line_gap: float = 17, weight: str | None = None, fill: str | None = None) -> str:
    attrs = [f'x="{x}"', f'y="{y}"', f'class="t {cls}"', f'text-anchor="{anchor}"']
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if fill:
        attrs.append(f'fill="{fill}"')
    out = [f"<text {' '.join(attrs)}>"]
    for i, line in enumerate(lines):
        dy = "0" if i == 0 else str(line_gap)
        out.append(f'<tspan x="{x}" dy="{dy}">{escape(line)}</tspan>')
    out.append("</text>")
    return "".join(out)


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "#31546F",
         radius: float = 10, dashed: bool = False, shadow: bool = False) -> str:
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    filt = ' filter="url(#shadow)"' if shadow else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" ry="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}{filt}/>')


def block(x: float, y: float, w: float, h: float, title: str, lines: list[str],
          fill: str, stroke: str, dashed: bool = False) -> str:
    parts = [rect(x, y, w, h, fill, stroke, 10, dashed, True)]
    parts.append(text([title], x + w / 2, y + 24, "h"))
    if lines:
        parts.append(text(lines, x + w / 2, y + 47, "s", line_gap=15))
    return "".join(parts)


def line(x1: float, y1: float, x2: float, y2: float, cls: str = "flow") -> str:
    return f'<path d="M{x1},{y1} L{x2},{y2}" class="{cls}"/>'


def poly(points: list[tuple[float, float]], cls: str = "flow") -> str:
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    return f'<path d="{d}" class="{cls}"/>'


def dot(x: float, y: float, label: str, fill: str = "#FFFFFF", r: float = 13) -> str:
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{COLORS["line"]}" stroke-width="1.5"/>'
            + text([label], x, y + 4, "b", weight="700"))


def tensor(x: float, y: float, w: float, h: float, fill: str, label: str) -> str:
    parts = []
    for d in (10, 5, 0):
        parts.append(f'<rect x="{x+d}" y="{y-d}" width="{w}" height="{h}" rx="4" fill="{fill}" '
                     f'stroke="{COLORS["line"]}" stroke-width="1.1" opacity="{0.55 + (10-d)/25:.2f}"/>')
    parts.append(text([label], x + w / 2 + 5, y + h + 17, "s"))
    return "".join(parts)


def save(name: str, parts: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")


def overall_figure() -> None:
    p = svg_start(1680, 980, "CoastTSA-Net overall framework")
    p += [text(["CoastTSA-Net: topology-sequence aligned UDA for cloudy sea-land segmentation"], 840, 38, "title"),
          text(["Solid arrows: inference path    Dashed orange: training-only supervision    Dashed blue: topology/control flow"], 840, 64, "subtitle")]

    # Teacher lane
    p += [rect(28, 88, 1624, 154, COLORS["orange_bg"], COLORS["orange"], 16, True),
          text(["EMA teacher and training-only targets"], 52, 114, "h", anchor="start", fill=COLORS["orange"]),
          block(70, 135, 190, 76, "Target weak view", ["x_t^w"], COLORS["white"], COLORS["orange"]),
          block(330, 127, 238, 92, "EMA teacher", ["parameters theta_bar", "no gradient"], COLORS["yellow_bg"], COLORS["orange"]),
          block(650, 122, 260, 102, "Pseudo semantic state", ["mask + confidence", "weak-view consistency"], COLORS["white"], COLORS["orange"]),
          block(990, 122, 285, 102, "Pseudo coastal topology", ["B, D, O, A and R", "stop-gradient"], COLORS["white"], COLORS["orange"]),
          block(1365, 132, 215, 82, "Target objectives", ["L_uda + consistency"], COLORS["red_bg"], COLORS["red"]),
          line(260, 173, 330, 173, "train"), line(568, 173, 650, 173, "train"), line(910, 173, 990, 173, "train"),
          line(1275, 173, 1365, 173, "train")]

    # Inputs
    p += [block(38, 302, 210, 100, "Source clear image", ["x_s + sea/land label y_s"], COLORS["blue_bg"], COLORS["blue"]),
          block(38, 462, 210, 100, "Target strong view", ["x_t^s + block masking"], COLORS["orange_bg"], COLORS["orange"]),
          dot(286, 432, "S/T", COLORS["white"], 17),
          poly([(248, 352), (286, 352), (286, 417)], "flow"),
          poly([(248, 512), (286, 512), (286, 447)], "flow")]

    # Student encoder area
    p += [rect(320, 274, 1300, 410, COLORS["gray_bg"], "#9BB0C0", 18, False),
          text(["Shared student network"], 344, 302, "h", anchor="start"),
          block(350, 340, 130, 92, "MiT stage 1", ["F1: 1/4, 64"], COLORS["blue_bg"], COLORS["blue"]),
          block(520, 340, 130, 92, "MiT stage 2", ["F2: 1/8, 128"], COLORS["blue_bg"], COLORS["blue"]),
          block(690, 340, 130, 92, "MiT stage 3", ["F3: 1/16, 320"], COLORS["blue_bg"], COLORS["blue"]),
          block(860, 340, 130, 92, "MiT stage 4", ["F4: 1/32, 512"], COLORS["blue_bg"], COLORS["blue"]),
          line(301, 432, 350, 386), line(480, 386, 520, 386), line(650, 386, 690, 386), line(820, 386, 860, 386)]

    # Topology and TSA
    p += [block(500, 510, 205, 106, "Reliable topology", ["predict B, D, O", "adaptive slots A", "reliability R"], COLORS["cyan_bg"], COLORS["teal"]),
          block(742, 498, 170, 118, "TSA at F2", ["topology reads", "local sequence", "gated write-back"], COLORS["teal_bg"], COLORS["teal"]),
          block(946, 498, 170, 118, "TSA at F3", ["topology reads", "local sequence", "gated write-back"], COLORS["teal_bg"], COLORS["teal"]),
          poly([(585, 432), (585, 468), (602, 468), (602, 510)], "aux"),
          poly([(650, 386), (670, 386), (670, 470), (827, 470), (827, 498)], "flow"),
          poly([(820, 386), (850, 386), (850, 455), (1031, 455), (1031, 498)], "flow"),
          line(705, 563, 742, 563, "aux"),
          poly([(705, 580), (720, 580), (720, 640), (925, 640), (925, 557), (946, 557)], "aux")]

    # Decoder and downstream modules
    p += [block(1158, 332, 180, 114, "SegFormer head", ["project F1/F2+/F3+/F4", "resize + concatenate", "1/4 fused feature F_D"], COLORS["yellow_bg"], COLORS["yellow"]),
          block(1378, 332, 188, 114, "CACR-CA", ["component-wise", "sea-coast-land", "local relation propagation"], COLORS["magenta_bg"], COLORS["magenta"]),
          block(1225, 522, 215, 106, "Geometry refinement", ["B/D/R gated residual", "shoreline-local correction"], COLORS["orange_bg"], COLORS["orange"]),
          block(1490, 526, 120, 96, "Output", ["sea / land", "mask"], COLORS["teal_bg"], COLORS["teal"]),
          poly([(480, 370), (1132, 370), (1132, 377), (1158, 377)], "flow"),
          poly([(827, 616), (827, 654), (1132, 654), (1132, 410), (1158, 410)], "flow"),
          poly([(1116, 557), (1140, 557), (1140, 430), (1158, 430)], "flow"),
          line(1338, 389, 1378, 389),
          poly([(1472, 446), (1472, 482), (1332, 482), (1332, 522)], "flow"),
          line(1440, 575, 1490, 575),
          poly([(705, 606), (1168, 606), (1168, 590), (1225, 590)], "aux")]

    # Paired alignment and losses
    p += [rect(28, 712, 1624, 226, COLORS["white"], "#9BB0C0", 16, False),
          text(["Structure-aware adaptation objectives"], 52, 742, "h", anchor="start"),
          block(70, 775, 300, 105, "Source supervised anchors", ["L_seg: CE + Dice", "L_topo: boundary/distance/orientation", "permutation-invariant component pairs"], COLORS["blue_bg"], COLORS["blue"]),
          block(430, 775, 340, 105, "Paired reliability alignment", ["reliable paired feature consistency", "low-reliability pixels are not forced", "to align one-to-one"], COLORS["orange_bg"], COLORS["orange"], True),
          block(830, 775, 360, 105, "Topology-conditioned prototypes", ["P(F_s | sea/coast/land)", "approximately P(F_t | sea/coast/land)", "reliability-weighted EMA memory"], COLORS["cyan_bg"], COLORS["teal"], True),
          block(1250, 775, 330, 105, "Total optimization", ["L = L_sup + lambda_u L_uda", "+ lambda_t L_topo + lambda_a L_align"], COLORS["red_bg"], COLORS["red"]),
          poly([(150, 402), (150, 700), (220, 700), (220, 775)], "train"),
          poly([(1472, 214), (1635, 214), (1635, 700), (600, 700), (600, 775)], "train"),
          poly([(827, 616), (827, 742), (1010, 742), (1010, 775)], "train"),
          line(370, 828, 430, 828, "train"), line(770, 828, 830, 828, "train"), line(1190, 828, 1250, 828, "train")]

    p += [text(["Inference keeps the student encoder, predicted coastal topology, TSA, SegFormer head, CACR-CA, and geometry refinement."],
               840, 956, "subtitle")]
    save("figure_1_coasttsa_framework.svg", p)


def tsa_figure() -> None:
    p = svg_start(1580, 920, "Topology-Sequence Alignment module")
    p += [text(["Topology-Sequence Alignment (TSA)"], 790, 40, "title"),
          text(["Topology selects trustworthy context, the sequence enriches component tokens, and enriched topology is written back locally."], 790, 66, "subtitle")]

    # Inputs
    p += [rect(24, 96, 330, 744, COLORS["gray_bg"], "#9BB0C0", 16),
          text(["Inputs at level l in {2,3}"], 48, 126, "h", anchor="start"),
          tensor(70, 174, 150, 104, COLORS["blue_bg"], "F_l in R^(H_l x W_l x C_l)"),
          block(58, 344, 260, 120, "Topology state T_l", ["B: boundary probability", "D: signed distance", "O: orientation", "A: component assignment", "R: reliability"], COLORS["cyan_bg"], COLORS["teal"]),
          block(58, 534, 260, 142, "Component tokenizer", ["sea / coast / land", "tokens for each active slot", "C_(k,z)", "void slot excluded", "from relation propagation"], COLORS["teal_bg"], COLORS["teal"]),
          poly([(145, 294), (145, 320), (188, 320), (188, 344)], "flow"),
          line(188, 464, 188, 534)]

    # Read stage
    p += [rect(390, 96, 520, 744, COLORS["teal_bg"], COLORS["teal"], 16),
          text(["A. Topology-guided sequence read"], 414, 126, "h", anchor="start"),
          block(430, 170, 192, 96, "Spatial sequence", ["S_l = Flatten(F_l)", "N_l = H_l W_l"], COLORS["blue_bg"], COLORS["blue"]),
          block(676, 170, 190, 96, "Topology tokens", ["C_l = {C_(k,z)}", "Q = W_q C_l"], COLORS["cyan_bg"], COLORS["teal"]),
          block(430, 326, 436, 122, "Restricted attention mask M_l", ["component support A", "boundary evidence B", "target reliability R", "local radius around component centre", "far or unreliable positions -> masked"], COLORS["white"], COLORS["teal"]),
          block(508, 508, 280, 128, "Masked cross-attention", ["Q from topology tokens", "K,V from sequence", "cost O(K N_l)", "no global N_l x N_l map"], COLORS["yellow_bg"], COLORS["yellow"]),
          block(508, 704, 280, 88, "Enriched topology", ["C_hat_l = C_l + Attn(Q,K,V;M_l)"], COLORS["cyan_bg"], COLORS["teal"]),
          poly([(354, 232), (390, 232), (390, 218), (430, 218)], "flow"),
          poly([(318, 606), (370, 606), (370, 148), (771, 148), (771, 170)], "aux"),
          line(526, 266, 570, 326, "aux"), line(771, 266, 735, 326, "aux"),
          poly([(648, 448), (648, 488), (648, 508)], "flow"),
          poly([(526, 266), (526, 482), (590, 482), (590, 508)], "flow"),
          poly([(771, 266), (771, 482), (708, 482), (708, 508)], "flow"),
          line(648, 636, 648, 704)]

    # Write stage
    p += [rect(946, 96, 610, 744, COLORS["magenta_bg"], COLORS["magenta"], 16),
          text(["B. Assignment-weighted local write-back"], 970, 126, "h", anchor="start"),
          block(994, 170, 210, 104, "Write weights", ["A_l x zone masks", "x R_l x near-coast gate", "normalized per pixel"], COLORS["cyan_bg"], COLORS["teal"]),
          block(1260, 170, 238, 104, "Token-to-pixel projection", ["A_l C_hat_l", "reshape to H_l x W_l", "1 x 1 channel projection"], COLORS["blue_bg"], COLORS["blue"]),
          block(1080, 354, 330, 110, "Coastal update U_l", ["support-weighted token message", "suppressed away from coastline", "and in unreliable cloud regions"], COLORS["white"], COLORS["magenta"]),
          dot(1245, 548, "+", COLORS["white"], 18),
          block(1030, 626, 432, 106, "Zero-initialized bounded residual", ["F_tilde_l = F_l + gamma_l U_l", "gamma_l = gamma_max tanh(gamma_hat_l)", "gamma_hat_l at t=0 is 0"], COLORS["yellow_bg"], COLORS["yellow"]),
          tensor(1195, 782, 130, 70, COLORS["teal_bg"], "F_tilde_l"),
          poly([(910, 750), (970, 750), (970, 222), (994, 222)], "aux"),
          line(1204, 222, 1260, 222),
          poly([(1379, 274), (1379, 320), (1245, 320), (1245, 354)], "flow"),
          line(1245, 464, 1245, 530),
          poly([(230, 224), (360, 224), (360, 820), (928, 820), (928, 548), (1227, 548)], "flow"),
          text(["identity feature"], 830, 812, "tiny"),
          line(1245, 566, 1245, 626),
          line(1245, 732, 1245, 782)]

    # Footer equations/legend
    p += [text(["Key property: fixing gamma_l = 0 exactly recovers the original MiT feature, enabling a controlled ablation."],
               790, 883, "subtitle")]
    save("figure_2_tsa_module.svg", p)


def cacr_figure() -> None:
    p = svg_start(1640, 980, "CACR-CA module")
    p += [text(["CACR-CA: coast-aware component-relation cross-attention"], 820, 40, "title"),
          text(["Adaptive components organize ordered sea-coast-land relations and restrict propagation to adjacent, direction-consistent shoreline segments."], 820, 66, "subtitle")]

    # Stage 1
    p += [rect(24, 96, 350, 790, COLORS["gray_bg"], "#9BB0C0", 16),
          text(["1. Adaptive coastal components"], 48, 126, "h", anchor="start"),
          tensor(74, 172, 160, 105, COLORS["blue_bg"], "F_D: fused decoder feature"),
          block(54, 338, 290, 118, "Topology predictor", ["boundary B", "signed distance D", "orientation O", "reliability R"], COLORS["cyan_bg"], COLORS["teal"]),
          block(54, 520, 290, 132, "K_max coast slots + void", ["feature similarity", "spatial compactness", "orientation agreement", "reliable boundary support", "void absorbs non-coast/cloud noise"], COLORS["orange_bg"], COLORS["orange"]),
          block(54, 722, 290, 112, "Soft assignment A", ["adaptive active-slot mass", "no equal-area constraint", "permutation-invariant supervision"], COLORS["white"], COLORS["orange"]),
          line(154, 294, 154, 338), line(199, 456, 199, 520), line(199, 652, 199, 722)]

    # Stage 2 tokens
    p += [rect(410, 96, 370, 790, COLORS["teal_bg"], COLORS["teal"], 16),
          text(["2. Ordered relation tokens"], 434, 126, "h", anchor="start"),
          block(446, 174, 298, 110, "Soft sea-coast-land zones", ["m_sea = (1-B) sigmoid(-D/tau)", "m_coast = B", "m_land = (1-B) sigmoid(D/tau)"], COLORS["white"], COLORS["teal"]),
          text(["For every active component k"], 595, 336, "b", weight="700"),
          block(438, 372, 86, 88, "Sea", ["C_(k,s)"], COLORS["blue_bg"], COLORS["blue"]),
          block(552, 372, 86, 88, "Coast", ["C_(k,c)"], COLORS["yellow_bg"], COLORS["yellow"]),
          block(666, 372, 86, 88, "Land", ["C_(k,l)"], COLORS["orange_bg"], COLORS["orange"]),
          line(524, 416, 552, 416), line(638, 416, 666, 416),
          block(446, 548, 298, 122, "Reliability-weighted pooling", ["C_(k,z) = Sum_i A_ik m_i^z R_i psi(F_i)", "/ (Sum_i A_ik m_i^z R_i + epsilon)", "void slot does not propagate"], COLORS["cyan_bg"], COLORS["teal"]),
          block(446, 734, 298, 98, "Pair supervision", ["P_same(i,j) = Sum_k A_ik A_jk", "supervise same local component", "not a fixed slot index"], COLORS["white"], COLORS["teal"]),
          poly([(374, 782), (410, 782), (410, 229), (446, 229)], "aux"),
          poly([(374, 782), (398, 782), (398, 609), (446, 609)], "aux"),
          poly([(744, 229), (764, 229), (764, 609), (744, 609)], "aux")]

    # Stage 3 relation graph
    p += [rect(816, 96, 390, 790, COLORS["magenta_bg"], COLORS["magenta"], 16),
          text(["3. Restricted relation propagation"], 840, 126, "h", anchor="start"),
          block(856, 170, 310, 132, "Intra-component cross-attention", ["sea <-> coast <-> land", "direct sea <-> land is masked", "preserves ordered transition", "across the shoreline"], COLORS["white"], COLORS["magenta"]),
          text(["Within component k"], 1010, 348, "b", weight="700"),
          dot(902, 408, "S", COLORS["blue_bg"], 24),
          dot(1010, 408, "C", COLORS["yellow_bg"], 24),
          dot(1118, 408, "L", COLORS["orange_bg"], 24),
          line(926, 408, 986, 408, "thin"), line(1034, 408, 1094, 408, "thin"),
          block(856, 502, 310, 122, "Inter-component coast graph", ["edge if centres are spatially adjacent", "and orientation is continuous", "inactive or distant slots are masked", "only coast tokens exchange messages"], COLORS["cyan_bg"], COLORS["magenta"]),
          dot(906, 700, "C1", COLORS["yellow_bg"], 23), dot(1010, 670, "C2", COLORS["yellow_bg"], 23),
          dot(1114, 716, "C3", COLORS["yellow_bg"], 23),
          line(930, 693, 987, 676, "thin"), line(1033, 680, 1091, 707, "thin"),
          text(["No edge to distant / direction-inconsistent coast"], 1010, 782, "s"),
          poly([(780, 416), (816, 416), (816, 236), (856, 236)], "flow"),
          line(1010, 302, 1010, 384), line(1010, 432, 1010, 502)]

    # Stage 4 writeback
    p += [rect(1242, 96, 374, 790, COLORS["orange_bg"], COLORS["orange"], 16),
          text(["4. Coastal write-back"], 1266, 126, "h", anchor="start"),
          block(1280, 184, 298, 112, "Token-to-pixel aggregation", ["use A x zone weights", "normalize overlapping components", "project back to decoder channels"], COLORS["white"], COLORS["orange"]),
          block(1280, 370, 298, 114, "Reliability coast gate", ["g = R x exp(-3 |D|)", "suppresses open sea / inland", "and uncertain cloudy pixels"], COLORS["cyan_bg"], COLORS["teal"]),
          dot(1429, 570, "+", COLORS["white"], 18),
          block(1280, 646, 298, 112, "Bounded residual output", ["F_D^+ = F_D + eta Delta F", "eta = eta_max tanh(eta_hat)", "eta_hat at t=0 is 0"], COLORS["yellow_bg"], COLORS["yellow"]),
          tensor(1360, 806, 130, 58, COLORS["teal_bg"], "relation-enhanced F_D^+"),
          poly([(1206, 570), (1242, 570), (1242, 240), (1280, 240)], "flow"),
          line(1429, 296, 1429, 370), line(1429, 484, 1429, 552),
          poly([(244, 224), (390, 224), (390, 902), (1224, 902), (1224, 570), (1411, 570)], "flow"),
          text(["identity F_D"], 820, 921, "tiny"),
          line(1429, 588, 1429, 646), line(1429, 758, 1429, 806)]

    p += [text(["Failure mode addressed: cloud edges, distant islands, and unrelated land blocks cannot exchange component messages merely because their appearance is similar."],
               820, 935, "subtitle")]
    save("figure_3_cacr_ca_module.svg", p)


if __name__ == "__main__":
    overall_figure()
    tsa_figure()
    cacr_figure()
    for path in sorted(OUT.glob("*.svg")):
        print(path)
