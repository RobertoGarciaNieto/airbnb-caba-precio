"""Piezas visuales de la página: CSS y bloques HTML (portada, tarjetas, pasos, recuadros de lectura).

Todo el texto de la página sigue en app.py; acá solo vive el "cómo se ve".
Pensado para proyector: tipografías grandes, mucho contraste, bloques cortos.
"""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]) { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
.block-container { max-width: 1600px; padding: 1.4rem 3rem 4rem 14rem; }
header[data-testid="stHeader"] { background: transparent; }
.stMarkdown p, .stMarkdown li { font-size: 1.12rem; line-height: 1.65; color: #333333; max-width: 1300px; }
.stMarkdown strong { color: #222222; }
.stCaption, [data-testid="stCaptionContainer"] { font-size: 0.95rem !important; color: #767676 !important; }
h1, h2, h3 { letter-spacing: -0.02em; color: #222222; }
.ancla { position: relative; top: -70px; visibility: hidden; height: 0; }

/* ------------------------------------------------------------ portada */
.hero { background: linear-gradient(135deg, #e61e4d 0%, #d70466 58%, #a50e48 100%); color: #fff;
        border-radius: 26px; padding: 3rem 3rem 2.6rem; margin-bottom: 1.2rem; position: relative; overflow: hidden; }
.hero::after { content: ""; position: absolute; right: -80px; top: -80px; width: 340px; height: 340px; border-radius: 50%;
               background: radial-gradient(circle, rgba(255,255,255,.30) 0%, rgba(240,138,36,0) 70%); }
.hero .eyebrow { font-size: .9rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 700; color: #ffd9dc; margin-bottom: .8rem; }
.hero h1 { color: #fff; font-size: 3.3rem; font-weight: 800; line-height: 1.08; margin: 0 0 1rem; max-width: 1100px; position: relative; z-index: 1; }
.hero p { color: #fff0f2 !important; font-size: 1.35rem !important; max-width: 1000px; margin: 0; line-height: 1.5; position: relative; z-index: 1; }
.hero .meta { margin-top: 1.6rem; font-size: .92rem; color: #ffc2c9; position: relative; z-index: 1; }

.kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 0 0 1.4rem; }
.kpi { background: #fff; border: 1px solid #e4e4e4; border-radius: 18px; padding: 1.1rem 1.2rem; box-shadow: 0 4px 16px rgba(0,0,0,.05); }
.kpi .n { font-size: 2.35rem; font-weight: 800; color: #008489; line-height: 1.05; }
.kpi .l { font-size: 1rem; color: #484848; margin-top: .35rem; line-height: 1.35; }

/* ------------------------------------------------------------ menú flotante con indicador de sección */
.flotante { position: fixed; left: 12px; top: 50%; transform: translateY(-50%); z-index: 999; display: flex; flex-direction: column; gap: 4px;
            padding: .65rem .45rem; background: rgba(255,255,255,.92); backdrop-filter: blur(10px); border: 1px solid #ececec;
            border-radius: 24px; box-shadow: 0 14px 36px rgba(0,0,0,.14); }
.flotante .riel { position: absolute; left: 25px; top: 30px; bottom: 30px; width: 3px; background: #ececec; border-radius: 3px; }
.flotante .riel i { display: block; width: 100%; height: 0; background: linear-gradient(180deg, #e61e4d, #d70466); border-radius: 3px; transition: height .25s ease-out; }
.flotante a { position: relative; display: flex; align-items: center; gap: .65rem; padding: .22rem; border-radius: 999px; color: #484848 !important;
              text-decoration: none !important; font-weight: 600; font-size: .98rem; white-space: nowrap; transition: background .2s, padding .25s; }
.flotante a .n { flex: 0 0 auto; width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
                 background: #f2f2f2; border: 2px solid #fff; font-weight: 800; font-size: .88rem; color: #484848; transition: background .2s, color .2s, transform .2s; }
.flotante a .t { margin-right: .8rem; }
.flotante a:hover { background: #fff0f1; }
.flotante a.activo { background: #fff0f1; }
.flotante a.activo .n { background: linear-gradient(135deg, #e61e4d, #d70466); color: #fff; transform: scale(1.1); }
.flotante a.activo .t { color: #d70466; font-weight: 800; }
[data-testid="stMain"] { scroll-behavior: smooth; }
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a, .stMarkdown h4 a, .stMarkdown h5 a, .stMarkdown h6 a { display: none !important; }

/* ------------------------------------------------------------ secciones */
.sec { margin: 3.2rem 0 1rem; }
.sec .num { display: inline-block; background: #008489; color: #fff; font-weight: 800; font-size: .95rem; padding: .25rem .8rem;
            border-radius: 999px; letter-spacing: .06em; }
.sec h2 { font-size: 2.35rem; font-weight: 800; line-height: 1.15; margin: .7rem 0 .5rem; }
.sec .lead { font-size: 1.3rem; color: #484848; line-height: 1.55; max-width: 1200px; margin: 0; }
.sub { font-size: 1.55rem; font-weight: 800; color: #222222; margin: 2.2rem 0 .3rem; line-height: 1.25; letter-spacing: -0.01em; }

/* ------------------------------------------------------------ tarjetas */
.cards { display: grid; gap: 14px; margin: 1rem 0 1.2rem; }
.cards.c1 { grid-template-columns: 1fr; }
.cards.c2 { grid-template-columns: repeat(2, 1fr); }
.cards.c3 { grid-template-columns: repeat(3, 1fr); }
.cards.c4 { grid-template-columns: repeat(4, 1fr); }
.card { background: #fff; border: 1px solid #e4e4e4; border-radius: 18px; padding: 1.2rem 1.3rem; box-shadow: 0 4px 16px rgba(0,0,0,.05); }
.card .ico { font-size: 1.9rem; line-height: 1; margin-bottom: .55rem; }
.card h4 { font-size: 1.15rem; font-weight: 700; margin: 0 0 .35rem; color: #222222; }
.card p { font-size: 1.02rem !important; line-height: 1.5 !important; margin: 0; color: #484848 !important; }
.card .big { font-size: 2.1rem; font-weight: 800; color: #008489; line-height: 1.05; margin-bottom: .25rem; }
.cards.centro .card { text-align: center; }
.card.dark { background: linear-gradient(135deg, #222222, #484848); border: none; }
.card.dark h4, .card.dark .big { color: #fff; }
.card.dark p { color: #ffe3e6 !important; }
.card.warn { border-left: 6px solid #fc642d; }
.card.ok { border-left: 6px solid #008489; }

.pasos { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 1.2rem 0 1.6rem; counter-reset: paso; }
.paso { background: #fff; border: 1px solid #e4e4e4; border-radius: 18px; padding: 1.3rem 1.3rem 1.2rem; position: relative; box-shadow: 0 4px 16px rgba(0,0,0,.05); }
.paso::before { counter-increment: paso; content: counter(paso); position: absolute; top: -14px; left: 18px; width: 34px; height: 34px; border-radius: 50%;
                background: #fc642d; color: #fff; font-weight: 800; display: flex; align-items: center; justify-content: center; font-size: 1.05rem; }
.paso h4 { margin: .5rem 0 .3rem; font-size: 1.2rem; font-weight: 700; }
.paso p { margin: 0; font-size: 1.03rem !important; line-height: 1.5 !important; color: #484848 !important; }

.flujo { display: flex; align-items: stretch; gap: 0; margin: 1.1rem 0 1.4rem; flex-wrap: wrap; }
.flujo .nodo { flex: 1 1 0; min-width: 150px; background: #f7f7f7; border: 1px solid #dddddd; border-radius: 16px; padding: 1rem 1.1rem; }
.flujo .nodo.fin { background: #008489; border-color: #008489; }
.flujo .nodo.fin h4, .flujo .nodo.fin p { color: #fff !important; }
.flujo .nodo h4 { margin: 0 0 .25rem; font-size: 1.08rem; font-weight: 700; color: #222222; }
.flujo .nodo p { margin: 0; font-size: .96rem !important; line-height: 1.4 !important; color: #484848 !important; }
.flujo .nodo .cant { font-size: 1.7rem; font-weight: 800; color: #008489; line-height: 1.1; }
.flujo .nodo.fin .cant { color: #ffd9dc; }
.flujo .flecha { align-self: center; font-size: 1.5rem; color: #b0b0b0; padding: 0 .3rem; }

/* ------------------------------------------------------------ recuadros de lectura */
.nota { border-radius: 16px; padding: 1rem 1.25rem; margin: .7rem 0 1rem; font-size: 1.08rem; line-height: 1.6; color: #333333; }
.nota b.t { display: block; font-size: .8rem; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .25rem; }
.nota.mirar { background: #e6f5f5; border-left: 6px solid #008489; } .nota.mirar b.t { color: #008489; }
.nota.dato { background: #fff0f1; border-left: 6px solid #ff5a5f; } .nota.dato b.t { color: #d93b41; }
.nota.ojo { background: #f2f2f2; border-left: 6px solid #484848; } .nota.ojo b.t { color: #484848; }

.glosario { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: .8rem 0 1rem; }
.glosario .g { background: #fff; border: 1px solid #e4e4e4; border-radius: 14px; padding: .9rem 1rem; }
.glosario .g b { display: block; color: #008489; font-size: 1.02rem; margin-bottom: .2rem; }
.glosario .g span { font-size: .96rem; line-height: 1.42; color: #484848; display: block; }

.cierre { background: linear-gradient(135deg, #222222 0%, #484848 100%); color: #fff; border-radius: 24px; padding: 2.2rem 2.4rem; margin: 1.4rem 0; }
.cierre h3 { color: #fff; font-size: 1.9rem; font-weight: 800; margin: 0 0 .8rem; }
.cierre p, .cierre li { color: #fff0f2 !important; font-size: 1.2rem !important; }

/* ------------------------------------------------------------ Probá el modelo */
.resultado { background: linear-gradient(135deg, #e61e4d 0%, #d70466 100%); border-radius: 22px; padding: 1.5rem 1.6rem; color: #fff; box-shadow: 0 10px 30px rgba(215,4,102,.30); }
.resultado .et { font-size: .85rem; letter-spacing: .12em; text-transform: uppercase; color: #ffd9dc; font-weight: 700; }
.resultado .precio { font-size: 3.6rem; font-weight: 800; line-height: 1.05; margin: .2rem 0 .1rem; }
.resultado .por { font-size: 1.05rem; color: #ffd0d5; }
.resultado .rango { margin-top: .9rem; padding-top: .8rem; border-top: 1px solid rgba(255,255,255,.2); font-size: 1.05rem; line-height: 1.45; color: #fff0f2; }
.resultado .rango b { color: #fff; font-size: 1.2rem; }
.aviso { background: #fff1ea; border-left: 5px solid #fc642d; border-radius: 10px; padding: .55rem .85rem; margin-top: .5rem; font-size: .95rem; line-height: 1.4; color: #5a2410; }
div[data-testid="stColumn"]:has(.st-key-caja_resultado) { position: sticky; top: 3.6rem; align-self: flex-start; }

/* ------------------------------------------------------------ componentes de Streamlit */
details { border-radius: 14px !important; border: 1px solid #dddddd !important; background: #fafafa; }
details summary p { font-weight: 700; font-size: 1.05rem; color: #006a6e; }
label[data-testid="stWidgetLabel"] p { font-size: 1rem; font-weight: 600; color: #222222; }
.stAlert p { font-size: 1rem; }

@media (max-width: 1100px) {
  .flotante { display: none; }
  .block-container { padding-left: 1.2rem; padding-right: 1.2rem; }
}
@media (max-width: 1000px) {
  .cards.c4, .glosario { grid-template-columns: repeat(2, 1fr); }
  .kpis { grid-template-columns: 1fr; }
  .cards.c3, .pasos { grid-template-columns: 1fr; }
  .hero { padding: 2rem 1.5rem; } .hero h1 { font-size: 2.2rem; } .sec h2 { font-size: 1.8rem; }
  div[data-testid="stColumn"]:has(.st-key-caja_resultado) { position: static; }
}
</style>
"""


def _plano(html: str) -> str:
    """Una sola línea: el markdown de Streamlit corta los bloques HTML en las líneas en blanco."""
    return " ".join(l.strip() for l in html.strip().splitlines() if l.strip())


def html(texto: str):
    st.markdown(_plano(texto), unsafe_allow_html=True)


def inyectar_css():
    st.markdown(CSS, unsafe_allow_html=True)


def portada(eyebrow, titulo, bajada, meta):
    html(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{titulo}</h1><p>{bajada}</p><div class="meta">{meta}</div></div>')


def kpis(items):
    celdas = "".join(f'<div class="kpi"><div class="n">{n}</div><div class="l">{l}</div></div>' for n, l in items)
    html(f'<div class="kpis">{celdas}</div>')


def nav(items):
    """Menú flotante a la izquierda: números siempre visibles, nombres al pasar el mouse, y marca la sección actual."""
    enlaces = ""
    for i, t in items:
        num, _, nombre = t.partition(" · ")
        enlaces += f'<a href="#{i}"><span class="n">{num}</span><span class="t">{nombre}</span></a>'
    html(f'<nav class="flotante"><div class="riel"><i></i></div>{enlaces}</nav>')


def seccion(num, ancla, titulo, bajada):
    html(f'<div class="ancla" id="{ancla}"></div><div class="sec"><span class="num">{num}</span><h2>{titulo}</h2><p class="lead">{bajada}</p></div>')


def subtitulo(texto):
    html(f'<div class="sub">{texto}</div>')


def nota(tipo, titulo, texto):
    html(f'<div class="nota {tipo}"><b class="t">{titulo}</b>{texto}</div>')


def tarjetas(items, cols=3, clase=""):
    """items: (icono, titulo, texto) o (icono, titulo, texto, clase_extra)."""
    celdas = ""
    for it in items:
        ico, tit, txt = it[:3]
        extra = it[3] if len(it) > 3 else clase
        i = f'<div class="ico">{ico}</div>' if ico else ""
        celdas += f'<div class="card {extra}">{i}<h4>{tit}</h4><p>{txt}</p></div>'
    html(f'<div class="cards c{cols}">{celdas}</div>')


def cifras(items, cols=3, centrar=False):
    """items: (cifra grande, texto) -> tarjetas con número protagonista (centradas si centrar=True)."""
    celdas = "".join(f'<div class="card"><div class="big">{n}</div><p>{t}</p></div>' for n, t in items)
    html(f'<div class="cards c{cols}{" centro" if centrar else ""}">{celdas}</div>')


def pasos(items):
    celdas = "".join(f'<div class="paso"><h4>{t}</h4><p>{x}</p></div>' for t, x in items)
    html(f'<div class="pasos">{celdas}</div>')


def flujo(items):
    """items: (cifra o '', titulo, texto, es_final)."""
    partes = []
    for i, (cant, tit, txt, fin) in enumerate(items):
        c = f'<div class="cant">{cant}</div>' if cant else ""
        partes.append(f'<div class="nodo{" fin" if fin else ""}">{c}<h4>{tit}</h4><p>{txt}</p></div>')
        if i < len(items) - 1:
            partes.append('<div class="flecha">→</div>')
    html(f'<div class="flujo">{"".join(partes)}</div>')


def glosario(items):
    html('<div class="glosario">' + "".join(f'<div class="g"><b>{t}</b><span>{d}</span></div>' for t, d in items) + "</div>")


JS_ANIMACIONES = """
<script>
(function () {
  // Menú flotante: marca la sección que se está leyendo y llena el riel con el avance de la página.
  if (!window.__menuListo) {
    window.__menuListo = true;
    var main = null;
    function actualizar() {
      main = main || document.querySelector('[data-testid="stMain"]');
      var anclas = document.querySelectorAll(".ancla");
      if (!main || !anclas.length) return;
      var linea = window.innerHeight * 0.4, actual = null;
      anclas.forEach(function (a) { if (a.getBoundingClientRect().top <= linea) actual = a.id; });
      document.querySelectorAll(".flotante a").forEach(function (l) {
        l.classList.toggle("activo", l.getAttribute("href") === "#" + actual);
      });
      var barra = document.querySelector(".flotante .riel i");
      var activo = document.querySelector(".flotante a.activo");
      if (barra) barra.style.height = activo ? Math.max(0, activo.offsetTop + activo.offsetHeight / 2 - 30) + "px" : "0px";
    }
    document.addEventListener("scroll", actualizar, { capture: true, passive: true });
    setInterval(actualizar, 500);
  }
})();
(function () {
  if (window.__animacionesListas) return;
  window.__animacionesListas = true;
  // Con "reducir movimiento" activado en el sistema, los bloques solo aparecen con un fundido, sin desplazarse.
  var sinMovimiento = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function cargar(src) {
    return new Promise(function (ok, mal) {
      var s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = mal;
      document.head.appendChild(s);
    });
  }
  cargar("https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js")
    .then(function () { return cargar("https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/ScrollTrigger.min.js"); })
    .then(iniciar)
    .catch(function () {});
  function iniciar() {
    gsap.registerPlugin(ScrollTrigger);
    var scroller = document.querySelector('[data-testid="stMain"]') || window;
    var SEL = ".hero, .kpi, .sec, .sub, .card, .paso, .nodo, .nota, .cierre";
    var vistos = new WeakSet();
    function preparar() {
      document.querySelectorAll(SEL).forEach(function (el) {
        if (vistos.has(el) || el.closest("details") || el.closest('[data-testid="stSidebar"]')) return;
        vistos.add(el);
        gsap.set(el, { opacity: 0, y: sinMovimiento ? 0 : 36 });
        ScrollTrigger.create({
          trigger: el, scroller: scroller, start: "top 94%", once: true,
          onEnter: function () {
            gsap.to(el, { opacity: 1, y: 0, duration: 0.7, ease: "power2.out", clearProps: "transform" });
          }
        });
      });
    }
    preparar();
    var t = null;
    new MutationObserver(function () { clearTimeout(t); t = setTimeout(preparar, 150); })
      .observe(document.body, { childList: true, subtree: true });
  }
})();
</script>
"""


def animaciones():
    """Entrada suave de los bloques al hacer scroll (GSAP + ScrollTrigger)."""
    st.html(JS_ANIMACIONES, unsafe_allow_javascript=True)
