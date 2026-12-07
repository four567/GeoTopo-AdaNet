"use strict";

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const { mathjax } = require("mathjax-full/js/mathjax.js");
const { TeX } = require("mathjax-full/js/input/tex.js");
const { SVG } = require("mathjax-full/js/output/svg.js");
const { liteAdaptor } = require("mathjax-full/js/adaptors/liteAdaptor.js");
const { RegisterHTMLHandler } = require("mathjax-full/js/handlers/html.js");
const { AllPackages } = require("mathjax-full/js/input/tex/AllPackages.js");

const outDir = process.argv[2];
if (!outDir) throw new Error("output directory required");
fs.mkdirSync(outDir, { recursive: true });

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({ packages: AllPackages });
const svgOut = new SVG({ fontCache: "local" });
const doc = mathjax.document("", { InputJax: tex, OutputJax: svgOut });

const equations = [
  ["eq01_problem", String.raw`\begin{aligned}\mathcal D_s&=\{(x_s^i,y_s^i)\}_{i=1}^{N_s},\qquad \mathcal D_t=\{x_t^j\}_{j=1}^{N_t},\\ G_\theta(x)&=p(y\mid x),\qquad y\in\{\mathrm{sea},\mathrm{land}\}.\end{aligned}`],
  ["eq02_features", String.raw`\begin{aligned}F_1&\in\mathbb R^{\frac H4\times\frac W4\times64},\quad F_2\in\mathbb R^{\frac H8\times\frac W8\times128},\\ F_3&\in\mathbb R^{\frac H{16}\times\frac W{16}\times320},\quad F_4\in\mathbb R^{\frac H{32}\times\frac W{32}\times512}.\end{aligned}`],
  ["eq03_topology", String.raw`\begin{aligned}T^l&=\{B^l,D^l,O^l,A^l,R^l\},\qquad O=(\sin2\theta,\cos2\theta),\\ m^{sea}&=(1-B)\sigma(-D/\tau_d),\quad m^{coast}=B,\quad m^{land}=(1-B)\sigma(D/\tau_d).\end{aligned}`],
  ["eq04_reliability", String.raw`\begin{aligned}R_{t,i}^{sem}&=q_{t,i}(1-e_{t,i}),\qquad q_{t,i}=\max_c p_{t,i}(c),\\ R_{t,i}^{view}&=\exp\!\left[-\operatorname{JS}(p_{t,i}^{(1)},p_{t,i}^{(2)})/\tau_v\right],\\ R_{t,i}^{str}&=\exp\!\left[-|B_{t,i}^{(1)}-B_{t,i}^{(2)}|/\tau_b-(1-O_{t,i}^{(1)\top}O_{t,i}^{(2)})/\tau_o\right],\\ R_{t,i}&=\operatorname{clip}(R_{t,i}^{sem}R_{t,i}^{view}R_{t,i}^{str},0,1).\end{aligned}`],
  ["eq05_assignment", String.raw`\ell_{ik}=\frac{\phi_i^\top c_k}{\sqrt d}-\lambda_x\frac{\|x_i-\mu_k\|_2^2}{\sigma_k^2}+\lambda_oO_i^\top O_k+\log(R_iB_i+\varepsilon)`],
  ["eq06_components", String.raw`\begin{aligned}P_{ij}^{same}&=\sum_{k=1}^{K_{max}}A_{ik}A_{jk},\\ C_{k,z}&=\frac{\sum_iA_{ik}m_i^zR_i\,\psi(F_i)}{\sum_iA_{ik}m_i^zR_i+\varepsilon},\qquad z\in\{sea,coast,land\}.\end{aligned}`],
  ["eq07_sequence_mask", String.raw`\begin{aligned}S_l&=\operatorname{Flatten}(F_l)\in\mathbb R^{N_l\times C_l},\qquad N_l=H_lW_l,\\ M_{l,ki}&=\begin{cases}\log(A_{l,ik}B_{l,i}R_{l,i}+\varepsilon)-\lambda_r\|x_{l,i}-\mu_{l,k}\|_2^2,&i\in\mathcal N_r(k),\\-\infty,&i\notin\mathcal N_r(k).\end{cases}\end{aligned}`],
  ["eq08_tsa", String.raw`\begin{aligned}\widehat C_l&=C_l+\operatorname{Attn}(W_qC_l,W_kS_l,W_vS_l;M_l),\\ \widetilde S_l&=S_l+\gamma_l(A_l\widehat C_l),\qquad \widetilde F_l=\operatorname{Reshape}(\widetilde S_l),\\ \gamma_l&=\gamma_{max}\tanh(\widehat\gamma_l),\qquad \widehat\gamma_l\big|_{t=0}=0.\end{aligned}`],
  ["eq09_prototype", String.raw`\begin{aligned}P_{d,l}^{z}&=\frac{\sum_im_{d,i}^{z}R_{d,i}\widetilde S_{d,l,i}}{\sum_im_{d,i}^{z}R_{d,i}+\varepsilon},\\ \mathcal L_{proto}&=\sum_{l,z}\left[1-\cos\!\left(P_{s,l}^{z},\operatorname{sg}(P_{t,l}^{z})\right)\right].\end{aligned}`],
  ["eq10_refinement", String.raw`\begin{aligned}G_R&=\sigma\!\left(\operatorname{Conv}_{3\times3}[F_D\Vert F_S\Vert B\Vert D\Vert R]\right),\\ \Delta F_R&=G_R\odot(F_S-\operatorname{Proj}(F_D)),\\ F_R&=F_D+\eta_R\Delta F_R,\qquad \eta_R=\eta_{max}\tanh(\widehat\eta_R),\quad \widehat\eta_R\big|_{t=0}=0.\end{aligned}`],
  ["eq11_ema", String.raw`\bar\theta\leftarrow\alpha\bar\theta+(1-\alpha)\theta`],
  ["eq12_total_loss", String.raw`\mathcal L=\mathcal L_{sup}+\lambda_u\mathcal L_{uda}+\lambda_t\mathcal L_{topo}+\lambda_a\mathcal L_{align}`],
  ["eq13_losses", String.raw`\begin{aligned}\mathcal L_{sup}&=\mathcal L_{CE}^{s}+\mathcal L_{Dice}^{s},\\ \mathcal L_{topo}&=\mathcal L_{boundary}^{s}+\lambda_d\mathcal L_{distance}^{s}+\lambda_p\mathcal L_{pair}^{s}+\lambda_c\mathcal L_{component-cons}^{t},\\ \mathcal L_{align}&=\mathcal L_{proto}^{s\leftrightarrow t}+\lambda_{ts}\mathcal L_{token-cons}^{t}.\end{aligned}`]
];

async function render(name, latex) {
  let svg = adaptor.outerHTML(doc.convert(latex, { display: true }));
  const a = svg.indexOf("<svg");
  const b = svg.indexOf("</svg>");
  svg = svg.slice(a, b + 6).replace(/<\?xml[^>]*>/g, "");
  if (!/xmlns="http:\/\/www\.w3\.org\/2000\/svg"/.test(svg)) {
    svg = svg.replace(/<svg /, '<svg xmlns="http://www.w3.org/2000/svg" ');
  }
  svg = svg.replace(/currentColor/g, "#000000");
  await sharp(Buffer.from(svg), { density: 330 })
    .trim({ background: "rgba(255,255,255,0)" })
    .extend({ top: 12, bottom: 12, left: 18, right: 18, background: { r: 255, g: 255, b: 255, alpha: 0 } })
    .png()
    .toFile(path.join(outDir, `${name}.png`));
}

(async () => {
  for (const [name, latex] of equations) await render(name, latex);
  console.log(`rendered ${equations.length} equations to ${outDir}`);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
