"""¿A qué precio publicar un alquiler temporario en CABA? — Entrega 4, grupo 5K09-06.

Corre con:  streamlit run app.py
Solo lee lo que generó build_app.py (app_data/); no entrena nada.

Esta versión está pensada como un póster para alguien que no sabe nada del proyecto: cuenta una historia
(problema -> datos -> qué descubrimos -> modelo -> explorá -> probá), usa pocas palabras técnicas y deja el
detalle para los desplegables "Detalle técnico".
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.isotonic import IsotonicRegression

import comodidades as CM
import estilo as E
import mapa as MP
import visual as V
from transformadores import COLUMNAS  # noqa: F401  (además, joblib necesita este módulo para cargar el modelo)

alt.data_transformers.disable_max_rows()
DATA = Path(__file__).parent / "app_data"
st.set_page_config(page_title="¿A qué precio publicar en Airbnb? · CABA", layout="wide")
V.inyectar_css()


@st.cache_resource
def cargar_modelo():
    return joblib.load(DATA / "modelo.joblib")


@st.cache_data
def cargar_datos():
    m = json.loads((DATA / "metricas.json").read_text(encoding="utf-8"))
    pub = pd.read_parquet(DATA / "publicaciones.parquet")
    pub["precio_txt"] = pub["price"].map(E.pesos)
    pub["pred_txt"] = pub["pred"].map(E.pesos)
    pub["error_txt"] = pub["error_rel"].map(lambda x: ("+" if x > 0 else "") + E.pct(x, 0))
    return m, pub


M, PUB = cargar_datos()
BARRIOS_GEO = st.cache_data(MP.leer_barrios)()
CORTES_PRECIO = [round(q, -3) for q in PUB["price"].quantile([0.2, 0.4, 0.6, 0.8])]
CLASES_PRECIO = E.clases_precio(CORTES_PRECIO)
UMBRAL_PUNTOS = 4000   # más publicaciones que esto: el mapa agrupa en celdas (dibujar decenas de miles traba el navegador)
MOD = cargar_modelo()
T, D, P = M["test"], M["datos"], M["particion"]
Q = {q["quintil"]: q for q in M["quintiles"]}
lo, hi = P["limite_inf"], P["limite_sup"]
TEST = PUB[PUB["conjunto"] == "test"]
N_MODELADAS = P["train"] + P["test"]
FECHA = "/".join(reversed(M["snapshot"].split("-")))
MEJORA = 1 - T["modelo"]["MAE"] / T["piso"]["MAE"]
ENTERO, PRIVADA = "Entire home/apt", "Private room"
# Caso más común de los datos: departamento entero en Palermo, 2 huéspedes, 1 dormitorio.
EJ_CASO = PUB[(PUB["neighbourhood_cleansed"] == "Palermo") & (PUB["room_type"] == ENTERO) & (PUB["accommodates"] == 2)
              & (PUB["bedrooms"].fillna(0) == 1)]


def pesos_corto(x):
    """$44 mil · $1,2 M — para rótulos que tienen que leerse de lejos."""
    if x >= 1e6:
        return "$" + f"{x / 1e6:.1f}".replace(".", ",") + " M"
    return "$" + f"{x / 1e3:.0f}" + " mil"


def grafico(ch, **kw):
    """Todos los gráficos con la misma tipografía grande y el mismo estilo limpio (se leen desde el fondo de la sala)."""
    ch = (ch.configure(font=E.FUENTE, background="rgba(0,0,0,0)")
          .configure_axis(labelFontSize=14, titleFontSize=14, titleFontWeight=600, titleColor=E.INK, labelColor="#484848",
                          gridColor="#ebebeb", domainColor="#b0b0b0", tickColor="#b0b0b0", titlePadding=12)
          .configure_legend(labelFontSize=14, titleFontSize=14, symbolSize=200, labelLimit=460, titleColor=E.INK, labelColor="#484848")
          .configure_title(fontSize=17, anchor="start", color=E.INK, fontWeight=700, offset=14)
          .configure_view(stroke=None))
    return st.altair_chart(ch, width="stretch", theme=None, **kw)


def con_signo(x, dec=0):
    return ("+" if x > 0 else "") + E.pct(x, dec)


# =============================================================== PORTADA
V.portada(
    "Ciencia de Datos · UTN FRM · 2026",
    "¿A qué precio publicar un alquiler temporario en Buenos Aires?",
    "Con solo cómo es un departamento y dónde queda, el modelo sugiere cuánto cobrar por noche. Tomamos el caso más "
    f"común: un departamento entero en Palermo, para 2 personas y con un dormitorio ({E.entero(len(EJ_CASO))} publicaciones). "
    f"Los alquileres reales cobran {E.pesos(round(EJ_CASO['price'].median(), -3))} por noche y el modelo sugiere "
    f"{E.pesos(round(EJ_CASO['pred'].median(), -3))}. En un caso típico se equivoca por el "
    f"{E.pct(T['modelo']['err_rel_mediano'], 0)} del precio: unos {E.pesos(round(T['modelo']['err_rel_mediano'] * 100_000, -3))} "
    "en un alquiler de $100.000.",
    f"Grupo 5K09-06 · Canzio, Fernández Rossi, García Nieto, Giacomelli, Moyano y Rubiales · "
    f"datos de Inside Airbnb, foto del {FECHA}")

V.kpis([
    (E.entero(D["filas"]), "publicaciones reales de Airbnb sobre las que aprendió el modelo"),
    (f"±{E.pct(T['modelo']['err_rel_mediano'], 0)}", "error típico: la mitad de las sugerencias queda más cerca que eso del precio real"),
    (f"−{E.pct(MEJORA, 0)}", "de error frente a adivinar siempre el precio típico"),
])

V.nav([("problema", "1 · El problema"), ("datos", "2 · Los datos"), ("hallazgos", "3 · Qué descubrimos"),
       ("modelo", "4 · El modelo"), ("explora", "5 · Explorá"), ("proba", "6 · Probalo vos"), ("conclusiones", "7 · Conclusiones")])

V.pasos([
    ("Contás cómo es tu departamento", "Barrio, cuántos huéspedes entran, dormitorios, baños y comodidades. Son datos que ya conocés antes de publicar."),
    ("Lo comparamos con miles de casos reales", f"El modelo ya miró {E.entero(P['train'])} publicaciones y aprendió qué hace que una noche sea más cara o más barata."),
    ("Te damos un precio y un rango", "Un número concreto para arrancar y el rango en el que cobra la mayoría de las publicaciones parecidas."),
])

# =============================================================== 1 · EL PROBLEMA
V.seccion("1 · EL PROBLEMA", "problema", "Poner el precio justo es más difícil de lo que parece",
          "Si pedís de más, nadie reserva. Si pedís de menos, regalás plata. Y cuando publicás por primera vez no tenés "
          "reseñas ni historial para guiarte: ¿cuánto cobrar la primera noche?")

# Gancho: el mismo departamento (2 huéspedes, 1 dormitorio) según el barrio.
ej = PUB[(PUB["room_type"] == ENTERO) & (PUB["accommodates"] == 2) & (PUB["bedrooms"].fillna(0) == 1)]
ej = (ej.groupby("neighbourhood_cleansed")["price"].agg(mediana="median", n="count").reset_index()
      .rename(columns={"neighbourhood_cleansed": "barrio"}))
ej = ej[ej["n"] >= 30].copy()
ej["txt"] = ej["mediana"].map(E.pesos)
barato, caro = ej.loc[ej["mediana"].idxmin()], ej.loc[ej["mediana"].idxmax()]
ej["extremo"] = ej["barrio"].isin([barato["barrio"], caro["barrio"]])
V.subtitulo(f"El mismo departamento cuesta {E.num(caro['mediana'] / barato['mediana'], 1)} veces más en {caro['barrio']} "
            f"que en {barato['barrio']}")
st.markdown(
    f"Imaginá que tenés un departamento para 2 personas, con un dormitorio, y querés alquilarlo por noche en Airbnb. "
    f"¿Cuánto cobrás? Fijate lo que pasa con **ese mismo departamento** según el barrio: en {barato['barrio']} el precio "
    f"típico es de {E.pesos(round(barato['mediana'], -3))} por noche y en {caro['barrio']}, de "
    f"{E.pesos(round(caro['mediana'], -3))}.")
yb = alt.Y("barrio:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=14, ticks=False, minExtent=140))
xb = alt.X("mediana:Q", title="Precio típico por noche (en pesos)", axis=alt.Axis(labelExpr=E.EJE_PESOS, tickCount=5),
           scale=alt.Scale(domain=[0, ej["mediana"].max() * 1.2]))
b_barrio = alt.Chart(ej).mark_bar(cornerRadiusEnd=4, size=15).encode(
    y=yb, x=xb,
    color=alt.condition("datum.extremo", alt.value(E.ACENTO), alt.value(E.PRIMARIO)),
    tooltip=[alt.Tooltip("barrio:N", title="Barrio"), alt.Tooltip("txt:N", title="Precio típico por noche"),
             alt.Tooltip("n:Q", title="Publicaciones comparadas")])
t_barrio = alt.Chart(ej).mark_text(align="left", dx=6, fontSize=13, fontWeight="bold", color=E.INK).encode(
    y=yb, x="mediana:Q", text="txt:N")
grafico((b_barrio + t_barrio).properties(height=24 * len(ej)))
V.nota("mirar", "Cómo leer este gráfico",
       f"Cada barra es un barrio y su largo es lo que cobra por noche un departamento entero para 2 personas con un dormitorio. "
       f"«Típico» quiere decir que la mitad de esos alquileres cobra menos y la otra mitad más. Solo mostramos los {len(ej)} barrios "
       f"con al menos 30 publicaciones de este tipo, para que el número sea confiable. En rojo, el más barato y el más caro.")
st.markdown(
    "El barrio no es lo único que mueve el precio: también cuentan el tamaño, las comodidades (aire acondicionado, pileta, "
    "ascensor, cochera…) y el tipo de alojamiento (departamento entero, habitación privada, de hotel o compartida). "
    "Por eso este proyecto se hace dos preguntas:")
st.markdown(
    "1. **¿De qué depende el precio de una noche?**\n"
    "2. **¿Se puede estimar un buen precio antes de publicar, usando solo lo que se sabe del alojamiento?**")

V.tarjetas([
    ("", "La pregunta", "¿A qué precio por noche conviene publicar un alquiler temporario en CABA, según cómo es la propiedad y dónde está?"),
    ("", "Qué respondemos", "Un precio sugerido por noche y un rango razonable, calculados a partir de lo que cobran publicaciones parecidas."),
    ("", "Qué no hacemos", "No predecimos si te van a reservar ni cuánto vas a ganar. Y usamos solo lo que sabés antes de publicar: nada de reseñas ni ocupación."),
])

V.subtitulo("Cómo lo hicimos, en 5 pasos")
V.flujo([
    ("1", "Bajamos los datos", "Listados públicos de Inside Airbnb para la Ciudad de Buenos Aires.", False),
    ("2", "Los limpiamos", "Un proceso automático (Airflow) corrige precios, arma columnas y controla la calidad.", False),
    ("3", "Buscamos patrones", "Nos preguntamos qué hace más cara una noche: ¿el tamaño? ¿el barrio? ¿la pileta?", False),
    ("4", "Entrenamos un modelo", "Un programa que aprende esos patrones y los usa para estimar precios.", False),
    ("5", "Lo pusimos a prueba", "Lo examinamos con publicaciones que nunca vio. Esta página es el resultado.", True),
])

V.subtitulo("El resultado, en un gráfico")
st.markdown(
    f"**Si no tuviéramos modelo y propusiéramos siempre el precio típico, nos equivocaríamos en {E.pesos(T['piso']['MAE'])} por noche. "
    f"Con el modelo, el error baja a {E.pesos(T['modelo']['MAE'])}: un {E.pct(MEJORA, 0)} menos.**")
dfA = pd.DataFrame({"opcion": ["Sin modelo: siempre el precio típico", "Con nuestro modelo"],
                    "error": [T["piso"]["MAE"], T["modelo"]["MAE"]]})
dfA["txt"] = dfA["error"].map(E.pesos)
barraA = alt.Chart(dfA).mark_bar(cornerRadiusEnd=8, size=56).encode(
    y=alt.Y("opcion:N", sort=None, title=None, axis=alt.Axis(labelLimit=340, labelFontSize=16, ticks=False, minExtent=320)),
    x=alt.X("error:Q", title="Error promedio por noche, en publicaciones que el modelo nunca vio",
            scale=alt.Scale(domain=[0, 62000]), axis=alt.Axis(labelExpr=E.EJE_PESOS, tickCount=6)),
    color=alt.Color("opcion:N", legend=None, scale=alt.Scale(domain=list(dfA["opcion"]), range=[E.GRIS, E.PRIMARIO])))
textoA = alt.Chart(dfA).mark_text(align="left", dx=8, fontSize=22, fontWeight="bold", color=E.INK).encode(
    y=alt.Y("opcion:N", sort=None), x="error:Q", text="txt:N")
grafico((barraA + textoA).properties(height=190))
with st.expander("Glosario"):
    V.glosario([
        ("Modelo", "Un programa que aprende patrones de miles de ejemplos y después estima un valor para un caso nuevo."),
        ("Publicación", "Un aviso de alquiler en Airbnb. Cada fila de nuestros datos es una publicación."),
        ("Mediana", "El valor del medio: la mitad de las publicaciones cuesta menos y la otra mitad más. Es más justa que el promedio."),
        ("Precio sugerido", "Lo que el modelo estima para una publicación, mirando sus características."),
        ("Error", "La diferencia entre el precio sugerido y el precio real. Cuanto más chico, mejor."),
        ("Entrenar", "La etapa en la que el modelo mira ejemplos con su precio real y aprende de ellos."),
        ("Examen (test)", "Publicaciones que el modelo nunca vio, para comprobar si realmente aprendió o solo memorizó."),
        ("Barrio, huéspedes…", "Las características de cada publicación que el modelo usa para estimar. Los especialistas les dicen «variables»."),
    ])
st.divider()

# =============================================================== 2 · LOS DATOS
V.seccion("2 · LOS DATOS", "datos", "Los datos: publicaciones reales, no inventadas",
          "Todo parte de Inside Airbnb, un proyecto que publica los listados de Airbnb de cada ciudad. Nosotros tomamos "
          f"la foto de Buenos Aires del {FECHA}.")

V.subtitulo("De dónde salen y cuántos son")
V.flujo([
    ("", "Inside Airbnb", f"Listados públicos de CABA, foto del {FECHA}.", False),
    ("", "Descarga y limpieza", "Un proceso automático de Apache Airflow baja el listado y lo limpia.", False),
    (E.entero(D["filas"]), "publicaciones limpias", f"Sin duplicados y con precio. Una fila = una publicación; {D['columnas']} columnas.", False),
    (E.entero(N_MODELADAS), "publicaciones para modelar", "Sacamos el 2 % con precios extremos, que son errores de carga.", True),
])
V.cifras([
    (E.entero(P["train"]), "publicaciones para entrenar (80 %): el modelo aprende de ellas."),
    (E.entero(P["test"]), "publicaciones de examen (20 %): el modelo nunca las vio y con ellas medimos el resultado."),
    ("0", "direcciones repetidas entre entrenamiento y examen. Así el modelo no puede «hacer trampa» reconociendo un edificio."),
])

V.subtitulo("Qué información usa el modelo")
V.tarjetas([
    ("", "Tamaño", "Cuántos huéspedes entran, cuántos dormitorios y baños tiene, y si el baño se comparte."),
    ("", "Tipo de alojamiento", "Departamento o casa entera, habitación privada, habitación de hotel o habitación compartida."),
    ("", "Ubicación", "El barrio y las coordenadas exactas. Con ellas el modelo mira qué cobran las publicaciones más cercanas."),
    ("", "Comodidades", "Aire acondicionado, pileta, ascensor, balcón o patio, cochera, escritorio y la cantidad total de comodidades."),
    ("", "Reglas del anfitrión", "Cuántas noches mínimas hay que reservar. Un alquiler mensual cobra menos por noche."),
    ("", "Lo que dejamos afuera", "Reseñas, calificaciones y disponibilidad: solo existen después de publicar y harían trampa en la predicción."),
], cols=3, clase="ok")

pr = pd.DataFrame({"price": M["histograma_precios"]})
pr = pr[pr["price"].between(lo, hi)]
V.subtitulo(f"La mitad de los alquileres cuesta menos de {E.pesos(D['precio_mediano'])} la noche")
histB = alt.Chart(pr).mark_bar(color=E.PRIMARIO, opacity=0.92, binSpacing=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X("price:Q", bin=alt.Bin(step=20000, extent=[0, 800000]), title="Precio por noche (en pesos)",
            axis=alt.Axis(labelExpr=E.EJE_PESOS, values=list(range(0, 800001, 100000)))),
    y=alt.Y("count():Q", title="Cantidad de publicaciones", axis=alt.Axis(labelExpr=E.EJE_ENTERO)),
    tooltip=[alt.Tooltip("count():Q", title="publicaciones")])
reglaB = alt.Chart(pd.DataFrame({"x": [D["precio_mediano"]]})).mark_rule(color=E.ACENTO, strokeWidth=3, strokeDash=[7, 4]).encode(x="x:Q")
textoB = alt.Chart(pd.DataFrame({"x": [D["precio_mediano"]], "t": [f"Mediana: {E.pesos(D['precio_mediano'])}"]})).mark_text(
    align="left", dx=8, fontSize=16, fontWeight="bold", color="#d93b41").encode(x="x:Q", y=alt.value(16), text="t:N")
textoB2 = alt.Chart(pd.DataFrame({"x": [790000], "t": ["Pocas publicaciones muy caras: la «cola» del mercado"]})).mark_text(
    align="right", fontSize=14, color=E.NEUTRO, fontStyle="italic").encode(x="x:Q", y=alt.value(250), text="t:N")
grafico((histB + reglaB + textoB + textoB2).properties(height=340))
V.nota("mirar", "Cómo leer este gráfico",
       "Cada barra cuenta cuántas publicaciones cobran un precio dentro de ese tramo de $20.000. La barra más alta es el precio más común. "
       f"La línea roja marca la mediana. La mitad central del mercado cobra entre {E.pesos(PUB['price'].quantile(.25))} y {E.pesos(PUB['price'].quantile(.75))}; hacia la derecha el mercado se estira con unos pocos alquileres de lujo.")
V.nota("dato", "Dato curioso",
       f"En los datos originales hay publicaciones de {E.pesos(D['precio_min'])} y hasta de {E.pesos(D['precio_max'])} la noche. "
       "Son errores de carga (alguien que se equivocó de ceros). Los sacamos para que no distorsionen todo.")

with st.expander("Detalle técnico: proceso, filtros y decisiones sobre los datos"):
    st.markdown(f"""
**De dónde salen.** Inside Airbnb, listados de Buenos Aires, foto del
**{M['snapshot']}**. Los descarga un programa automático (hecho con Apache Airflow, una herramienta que ejecuta tareas
en orden y avisa si alguna falla) que trabaja en dos etapas: primero guarda el archivo tal cual y después arma una
versión limpia. Las tareas, en orden:

1. **Esperar y comprobar la fuente.** Una tarea revisa cada 5 minutos, hasta 30, que Inside Airbnb responda. Si no
   responde, el programa usa la última copia válida que guardó, para no frenar todo.
2. **Descargar.** Otra tarea baja el listado comprimido tal cual lo publica Inside Airbnb (la etapa "cruda").
3. **Limpiar.** Una tarea convierte el precio de texto (“$86,206.29”) a número, reconstruye la cantidad de baños a partir
   del texto del anfitrión (la columna original viene multiplicada por 10), cuenta cuántas comodidades tiene cada
   publicación y marca con sí o no las seis que miramos una por una (la etapa "limpia").
4. **Controlar la calidad.** Una última tarea verifica criterios mínimos y recién ahí da por válido el listado nuevo.

El código completo está en la carpeta `pipeline/` del repositorio.

**Qué es una fila.** Una publicación activa de alquiler temporario en CABA. La versión limpia tiene
**{E.entero(D['filas'])} filas**, {D['columnas']} columnas y {D['barrios']} barrios.

**Qué se filtró, paso por paso.**

| Paso | Filas | Por qué |
|---|---|---|
| Listado crudo de Inside Airbnb | ver el registro de la descarga | — |
| Sin precio vacío | ver el registro de la limpieza | sin precio no hay nada que predecir |
| Sin repetidos (mismo identificador) | **{E.entero(D['filas'])}** | una publicación, una fila |
| Separación por ubicación (80 % / 20 %) | entrenamiento {E.entero(P['train_antes'])} · prueba {E.entero(P['test_antes'])} | una misma ubicación nunca queda de los dos lados |
| Se descarta el 1 % más barato y el 1 % más caro (calculado solo con las de entrenamiento) | entrenamiento **{E.entero(P['train'])}** · prueba **{E.entero(P['test'])}** | los precios fuera de {E.pesos(lo)}–{E.pesos(hi)} son errores de carga o casos únicos |

**Datos que dejamos afuera por fuga**: la cantidad de reseñas, el puntaje de las reseñas y la disponibilidad del
calendario (a 30, 90 y 365 días). No existen cuando se publica por primera vez. Las probamos igual en la Entrega 3:
bajarían el error, pero reflejan la demanda *después* de haber puesto el precio.

**Datos vacíos que tienen explicación.** {E.entero(D['nulos_bedrooms'])} publicaciones no informan dormitorios: son
monoambientes, y se completan con 0.

**Cómo se construyó el gráfico.** Es un histograma de los precios de todas las publicaciones de la versión limpia. Se
agrupan según el logaritmo del precio (así cada marca del eje vale diez veces más que la anterior) y el eje se rotula de
vuelta en pesos. El eje vertical usa raíz cuadrada para que los pocos casos extremos se vean (en escala lineal miden
menos de un píxel).
""")
st.divider()

# =============================================================== 3 · LO QUE DESCUBRIMOS
V.seccion("3 · QUÉ DESCUBRIMOS", "hallazgos", "Antes de modelar, le hicimos preguntas a los datos",
          "Cada pregunta es una hipótesis: una idea que podía salir bien o mal. Estas son las dos que más pesan en el precio.")

# ---- H1 · capacidad
log_p = np.log(PUB["price"])
r_pearson = PUB["accommodates"].corr(log_p)
r_spearman = PUB["accommodates"].corr(log_p, method="spearman")
h1 = PUB[PUB["accommodates"].between(1, 8)].groupby("accommodates")["price"].agg(mediana="median", n="count").reset_index()
h1["txt"] = h1["mediana"].map(E.pesos)
m1, m4, m8 = (h1.loc[h1["accommodates"] == k, "mediana"].iloc[0] for k in (1, 4, 8))
V.subtitulo(f"Cada huésped extra suma: de {E.pesos(m1)} para 1 persona a {E.pesos(m8)} para 8")
barrasH1 = alt.Chart(h1).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
    x=alt.X("accommodates:O", title="Cuántos huéspedes entran en el alojamiento", axis=alt.Axis(labelAngle=0, labelFontSize=16)),
    y=alt.Y("mediana:Q", title="Precio mediano por noche", axis=alt.Axis(labelExpr=E.EJE_PESOS)),
    color=alt.Color("mediana:Q", legend=None, scale=alt.Scale(range=["#9adbd4", "#00424a"])),
    tooltip=[alt.Tooltip("accommodates:O", title="huéspedes"), alt.Tooltip("txt:N", title="precio mediano"),
             alt.Tooltip("n:Q", title="publicaciones")])
etqH1 = alt.Chart(h1).mark_text(dy=-10, fontSize=15, fontWeight="bold", color=E.INK).encode(x="accommodates:O", y="mediana:Q", text="txt:N")
notaH1 = alt.Chart(pd.DataFrame({"t": [f"De 1 a 4 huéspedes el precio se multiplica por {E.num(m4 / m1, 1)}"]})).mark_text(
    align="left", fontSize=17, fontWeight="bold", color="#d93b41").encode(x=alt.value(12), y=alt.value(14), text="t:N")
grafico((barrasH1 + etqH1 + notaH1).properties(height=380))
V.nota("mirar", "Cómo leer este gráfico",
       "Cada barra es un tamaño de alojamiento. Su altura es el precio mediano: la mitad de esas publicaciones cobra menos y la otra mitad más. "
       "Cuanto más oscura la barra, más cara la noche.")
V.nota("dato", "Qué significa",
       "El tamaño es el factor que más pesa en el precio. Por eso, en el modelo, «cuántos huéspedes entran» es la pista número uno "
       f"(más abajo lo vemos). La relación entre los dos es fuerte: {E.num(r_pearson)} en una escala de 0 a 1, donde 0 es ninguna "
       "relación y 1, que suben siempre a la par.")

# ---- H1 · detalle: el precio por persona
h1["por_persona"] = h1["mediana"] / h1["accommodates"]
h1["txt_pp"] = h1["por_persona"].map(E.pesos)
h1["etq_pp"] = h1["por_persona"].map(pesos_corto)
pp2, pp4 = (h1.loc[h1["accommodates"] == k, "por_persona"].iloc[0] for k in (2, 4))
m_cap2, m_cap4 = (h1.loc[h1["accommodates"] == k, "mediana"].iloc[0] for k in (2, 4))
V.subtitulo(f"Pero al sumar personas, cada una sale más barata: de {E.pesos(pp2)} por persona con 2 huéspedes a {E.pesos(pp4)} con 4")
st.markdown(f"Duplicar la capacidad de 2 a 4 personas no duplica el precio: sube un {E.pct(m_cap4 / m_cap2 - 1, 0)}. "
            "Si repartimos el precio mediano entre los huéspedes:")
barrasPP = alt.Chart(h1).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=E.PRIMARIO).encode(
    x=alt.X("accommodates:O", title="Cuántos huéspedes entran en el alojamiento", axis=alt.Axis(labelAngle=0, labelFontSize=16)),
    y=alt.Y("por_persona:Q", title="Precio mediano por persona y por noche", axis=alt.Axis(labelExpr=E.EJE_PESOS)),
    tooltip=[alt.Tooltip("accommodates:O", title="huéspedes"), alt.Tooltip("txt_pp:N", title="precio por persona")])
etqPP = alt.Chart(h1).mark_text(dy=-10, fontSize=15, fontWeight="bold", color=E.INK).encode(
    x="accommodates:O", y="por_persona:Q", text="etq_pp:N")
grafico((barrasPP + etqPP).properties(height=340))
V.nota("mirar", "Cómo leer este gráfico",
       "Es el mismo precio mediano del gráfico anterior, dividido por la cantidad de huéspedes. Cada barra muestra cuánto paga, en el caso "
       "típico, cada persona por noche.")
V.nota("dato", "Qué significa",
       "El precio no sube parejo: al pasar de 2 a 4 personas, cada una paga bastante menos, y de ahí en adelante el precio por persona se "
       "mantiene. Por eso al modelo no le alcanza con saber cuántas personas entran: también le damos cuántos dormitorios y baños hay, "
       "para que vea si el espacio está bien aprovechado.")

# ---- H2 · tipo de alojamiento
sub_e, sub_p = PUB[PUB["room_type"] == ENTERO], PUB[PUB["room_type"] == PRIVADA]
v = {("todas", "e"): sub_e["price"].median(), ("todas", "p"): sub_p["price"].median(),
     ("dos", "e"): sub_e[sub_e["accommodates"] == 2]["price"].median(), ("dos", "p"): sub_p[sub_p["accommodates"] == 2]["price"].median()}
plus_todas, plus_dos = v[("todas", "e")] / v[("todas", "p")] - 1, v[("dos", "e")] / v[("dos", "p")] - 1
V.subtitulo(f"Alquilar el departamento entero cuesta {E.pct(plus_todas, 0)} más que una habitación privada")
st.markdown("En Airbnb se puede alquilar un departamento o casa entera, o solo una habitación dentro de una vivienda que se "
            "comparte. ¿Cuánto vale tener todo el lugar para uno? Para responderlo comparamos el precio típico por noche "
            "de los dos tipos de alojamiento.")
G_TODAS, G_DOS = "Todas las publicaciones", "Solo alojamientos para 2 personas"
T_ENT, T_PRI = "Departamento o casa entera", "Habitación privada"
d3 = pd.DataFrame([
    {"grupo": G_TODAS, "tipo": T_ENT, "v": v[("todas", "e")]}, {"grupo": G_TODAS, "tipo": T_PRI, "v": v[("todas", "p")]},
    {"grupo": G_DOS, "tipo": T_ENT, "v": v[("dos", "e")]}, {"grupo": G_DOS, "tipo": T_PRI, "v": v[("dos", "p")]}])
d3["txt"] = d3["v"].map(E.pesos)
d3["nombre"] = d3["tipo"].map({T_ENT: "Departamento entero", T_PRI: "Habitación privada"})
d3["base"] = 0
col_tipo = alt.Scale(domain=[T_ENT, T_PRI], range=[E.PRIMARIO, E.ACENTO])
xg = alt.X("grupo:N", sort=[G_TODAS, G_DOS], title=None, axis=alt.Axis(labelAngle=0, labelFontSize=16, labelLimit=320))
bar3 = alt.Chart(d3).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
    x=xg, xOffset="tipo:N", y=alt.Y("v:Q", title="Precio mediano por noche", scale=alt.Scale(domain=[0, 135000]),
                                       axis=alt.Axis(labelExpr=E.EJE_PESOS)),
    color=alt.Color("tipo:N", title=None, scale=col_tipo, legend=None))
txt3 = alt.Chart(d3).mark_text(dy=-9, fontSize=15, fontWeight="bold", color=E.INK).encode(x=xg, xOffset="tipo:N", y="v:Q", text="txt:N")
nom3 = alt.Chart(d3).mark_text(baseline="bottom", dy=-14, fontSize=16, fontWeight="bold", color="#ffffff").encode(
    x=xg, xOffset="tipo:N", y="base:Q", text="nombre:N")
plus3 = alt.Chart(pd.DataFrame({"grupo": [G_TODAS, G_DOS], "y": [v[("todas", "e")], v[("dos", "e")]],
                                "t": [f"{E.pct(plus_todas, 0)} más caro", f"{E.pct(plus_dos, 0)} más caro"]})).mark_text(
    dy=-40, fontSize=20, fontWeight="bold", color="#d93b41").encode(x=xg, y="y:Q", text="t:N")
grafico((bar3 + nom3 + txt3 + plus3).properties(height=400))
V.nota("mirar", "Cómo leer este gráfico",
       "Cada par de barras compara el precio típico por noche de los dos tipos de alojamiento (típico: la mitad de las "
       "publicaciones cobra menos y la otra mitad más). En el primer par entran todas las publicaciones: el departamento "
       f"entero cuesta {E.pct(plus_todas, 0)} más, casi el doble. Pero un departamento entero también suele ser más grande, y eso "
       "influye en el precio. Por eso el segundo par compara solo alojamientos para 2 personas, del mismo tamaño: la "
       f"diferencia baja a {E.pct(plus_dos, 0)}, pero sigue siendo grande.")
V.nota("dato", "Qué significa",
       f"Aun a igual capacidad, el departamento entero cobra {E.pct(plus_dos, 0)} más. El huésped paga por la privacidad: "
       "tener todo el lugar para él.")

with st.expander("Detalle técnico: cómo se midieron las hipótesis"):
    H2, H4 = M["h2"], M["h4"]
    st.markdown(f"""
**H1 — el tamaño.** Medimos qué tan juntos suben la cantidad de huéspedes y el precio con el coeficiente de correlación
(de 0 a 1: cuanto más cerca de 1, más a la par suben). Con los precios sin tratar, unos pocos errores de carga distorsionan la
medición. Trabajando con el logaritmo del precio y sin el 1 % más barato y el 1 % más caro, la correlación es
**{E.num(r_pearson, 3)}** (de Pearson) y **{E.num(r_spearman, 3)}** (de Spearman, que no supone que la relación sea una recta).
Por eso la capacidad entra al modelo y el precio se predice en escala logarítmica.

**H2 — tipo de alojamiento.** Departamento entero contra habitación privada. La *separación* mide cuánto se distinguen dos
grupos: la diferencia entre sus promedios dividida por cuánto varían los precios dentro de cada uno (con menos de 0,2 la
diferencia es despreciable y con más de 0,8, muy grande). Acá da {E.num(M['h3']['sep'])}. Con 2 huéspedes, la mediana es
{E.pesos(M['h3']['mediana_entero_2p'])} contra {E.pesos(M['h3']['mediana_privada_2p'])}.

**H4 — la pileta.** Solo departamentos enteros. A nivel ciudad, la separación entre los que tienen pileta y los que no es
{E.num(H4['sep_global'])}. Dentro de cada barrio, mezclando tamaños, cae a {E.num(H4['sep_solo_barrio'])}: parece que la pileta
casi no suma. Pero los departamentos con pileta son más chicos ({E.num(H4['tamano_con']['huespedes'])} huéspedes en promedio
contra {E.num(H4['tamano_sin']['huespedes'])} sin pileta, porque son torres nuevas con amenities) y eso esconde el efecto.
Si se fija el tamaño en 2 huéspedes dentro del mismo barrio, la separación sube a **{E.num(H4['sep_barrio_y_tamano'])}**
({H4['barrios_sobre_corte']} de {len(H4['barrios'])} barrios por encima de 0,2). El plus de la pileta existe, pero solo aparece
al comparar alojamientos del mismo tamaño y del mismo barrio, y varía mucho de un barrio a otro. Por eso el modelo trae una
columna que mide la pileta barrio por barrio.

**Una hipótesis que no se sostuvo: el sello Superhost.** Los anfitriones con sello Superhost cobran una mediana de
{E.pesos(H2['mediana_super'])} contra {E.pesos(H2['mediana_no_super'])} de los demás, y parece un premio por la reputación. Pero la
separación entre los dos grupos es solo **{E.num(H2['sep_global'])}** y, dentro de las habitaciones privadas,
{E.num(H2['sep_hab_privada'])}: despreciable. Los Superhosts tienen más departamentos enteros y en barrios caros; a igual
propiedad, el sello no permite cobrar más. En la Entrega 3, agregar este dato al modelo no bajó el error más que lo que varía el
resultado entre una prueba y otra, así que el modelo no lo usa.

**Cómo se construyeron los gráficos.** Para cada cantidad de huéspedes de 1 a 8 tomamos la mediana (el valor del medio) del
precio de las publicaciones usadas en el modelo. Se omiten los {E.entero((PUB['accommodates'] > 8).sum())} alojamientos para más de
8 personas, que son muy pocos. El gráfico del precio por persona divide esa mediana por la cantidad de huéspedes. En el de tipo de
alojamiento, la segunda comparación fija la capacidad en 2 huéspedes para que el tamaño no distorsione.
""")
st.divider()

# =============================================================== 4 · EL MODELO
V.seccion("4 · EL MODELO", "modelo", "El modelo: un tasador que estudió miles de publicaciones",
          "Un modelo no es magia: es un programa que mira muchos ejemplos con su precio real, descubre qué características hacen "
          "subir o bajar ese precio y usa lo aprendido para estimar casos nuevos.")
V.pasos([
    ("Aprende", f"Le mostramos {E.entero(P['train'])} publicaciones con su precio real. Detecta patrones: «más huéspedes, más caro»; «Palermo y Recoleta, más caros»…"),
    ("Rinde examen", f"Le damos {E.entero(P['test'])} publicaciones que nunca vio, sin el precio, y le pedimos que lo estime."),
    ("Comparamos", "Ponemos el precio que estimó al lado del real. La diferencia es el error. Si es chico, aprendió de verdad."),
])

# ---- ¿Por qué ese modelo?
NOMBRES_MOD = {"Piso (mediana)": "Adivinar el precio típico", "Regresión lineal": "Fórmula simple (lineal)",
               "Árbol de decisión": "Un árbol de decisión", "Bosque aleatorio": "Bosque de árboles",
               "Gradient boosting": "Boosting", "Gradient boosting ajustado": "Boosting ajustado (elegido)"}
comp = pd.DataFrame(M["comparacion"])
comp["nombre"] = comp["modelo"].map(lambda m: NOMBRES_MOD.get(m, m))
comp["txt"] = comp["MAE"].map(E.pesos)
elegido = NOMBRES_MOD["Gradient boosting ajustado"]
V.subtitulo("Probamos varios modelos y nos quedamos con el que menos se equivoca")
orden_m = list(comp.sort_values("MAE", ascending=False)["nombre"])
barraM = alt.Chart(comp).mark_bar(cornerRadiusEnd=7, size=34).encode(
    y=alt.Y("nombre:N", sort=orden_m, title=None, axis=alt.Axis(labelLimit=330, labelFontSize=15, ticks=False, minExtent=250)),
    x=alt.X("MAE:Q", title="Error promedio por noche (menos es mejor)", scale=alt.Scale(domain=[0, 62000]), axis=alt.Axis(labelExpr=E.EJE_PESOS, values=[0, 10000, 20000, 30000, 40000, 50000, 60000])),
    color=alt.condition(alt.datum.nombre == elegido, alt.value(E.PRIMARIO), alt.value(E.GRIS)))
etqM = alt.Chart(comp).mark_text(align="left", dx=8, fontSize=16, fontWeight="bold", color=E.INK).encode(
    y=alt.Y("nombre:N", sort=orden_m), x="MAE:Q", text="txt:N")
grafico((barraM + etqM).properties(height=300))

# ---- Real vs sugerido
V.subtitulo("Precio real contra precio sugerido: cuánto se parecen")
st.markdown("Cada punto es una publicación **del examen** (que el modelo nunca vio). Si el modelo fuera perfecto, todos los puntos "
            "caerían sobre la línea negra.")
LIM = 500_000
tst = TEST.copy()
fuera = int(((tst["price"] > LIM) | (tst["pred"] > LIM)).sum())
tst["clase"] = pd.cut(tst["error_rel"], [-10, E.CORTES_ERROR[0], E.CORTES_ERROR[1], 100], labels=E.CLASES_ERROR).astype(str)
tst["precio_txt"], tst["pred_txt"] = tst["price"].map(E.pesos), tst["pred"].map(E.pesos)
tst["barrio"] = tst["neighbourhood_cleansed"]
esc = alt.Scale(domain=[0, LIM], nice=False)
ptsRS = alt.Chart(tst[["price", "pred", "clase", "precio_txt", "pred_txt", "barrio"]]).mark_circle(size=26, opacity=0.5, clip=True).encode(
    x=alt.X("price:Q", scale=esc, title="Precio real por noche", axis=alt.Axis(labelExpr=E.EJE_PESOS, values=[0, 100000, 200000, 300000, 400000, 500000])),
    y=alt.Y("pred:Q", scale=esc, title="Precio que sugiere el modelo", axis=alt.Axis(labelExpr=E.EJE_PESOS, values=[0, 100000, 200000, 300000, 400000, 500000])),
    color=alt.Color("clase:N", title=None, sort=E.CLASES_ERROR, scale=alt.Scale(domain=E.CLASES_ERROR, range=E.COLORES_ERROR),
                    legend=alt.Legend(orient="bottom", direction="vertical", labelLimit=380)),
    tooltip=[alt.Tooltip("barrio:N"), alt.Tooltip("precio_txt:N", title="precio real"), alt.Tooltip("pred_txt:N", title="precio sugerido")])
xs = [0, LIM]
banda = alt.Chart(pd.DataFrame({"x": xs, "a": [0, LIM * 0.8], "b": [0, LIM * 1.2]})).mark_area(color="#008489", opacity=0.12, clip=True).encode(
    x=alt.X("x:Q", scale=esc), y=alt.Y("a:Q", scale=esc), y2="b:Q")
diagRS = alt.Chart(pd.DataFrame({"v": xs})).mark_line(color=E.MARCA, strokeWidth=2.5, strokeDash=[7, 5]).encode(
    x=alt.X("v:Q", scale=esc), y=alt.Y("v:Q", scale=esc))
arriba = alt.Chart(pd.DataFrame({"x": [12000], "y": [478000], "t": ["▲ Arriba de la línea: el modelo pidió de más"]})).mark_text(
    align="left", fontSize=15, fontWeight="bold", color="#b94618").encode(x=alt.X("x:Q", scale=esc), y=alt.Y("y:Q", scale=esc), text="t:N")
abajo = alt.Chart(pd.DataFrame({"x": [488000], "y": [22000], "t": ["▼ Abajo: el modelo pidió de menos"]})).mark_text(
    align="right", fontSize=15, fontWeight="bold", color="#006a6e").encode(x=alt.X("x:Q", scale=esc), y=alt.Y("y:Q", scale=esc), text="t:N")
zona = alt.Chart(pd.DataFrame({"x": [420000], "y": [352000], "t": ["Zona de acierto (±20 %)"]})).mark_text(
    align="center", angle=0, fontSize=14, fontStyle="italic", color=E.PRIMARIO).encode(x=alt.X("x:Q", scale=esc), y=alt.Y("y:Q", scale=esc), text="t:N")
cg, cd = st.columns([3, 1.25], gap="large")
with cg:
    grafico((banda + ptsRS + diagRS + arriba + abajo + zona).properties(height=520))
with cd:
    V.cifras([
        (E.pct((tst["error_rel"].abs() < 0.2).mean(), 0), "de las sugerencias queda a menos de 20 % del precio real."),
        (E.pct((tst["error_rel"].abs() < 0.3).mean(), 0), "queda a menos de 30 %."),
        (E.pct((tst["error_rel"].abs() < 0.5).mean(), 0), "queda a menos de 50 %."),
    ], cols=1)
st.caption(f"Se muestran precios hasta {E.pesos(LIM)}; quedan fuera del cuadro {E.entero(fuera)} publicaciones de lujo "
           f"({E.pct(fuera / len(tst), 1)} del examen).")
V.nota("mirar", "Cómo leer este gráfico",
       "Mirá la nube de puntos: sigue la línea negra, así que el modelo captó la tendencia. La franja verde clara es la zona de acierto: "
       "los puntos grises son sugerencias que cayeron a menos de 20 % del precio real. Los naranjas son casos en que el modelo pidió demasiado; los verde azulados, demasiado poco.")

# ---- Dónde acierta
NOMBRES_Q = {"1 · más baratas": "Las más baratas", "2": "Baratas", "3": "Del medio", "4": "Caras", "5 · más caras": "Las más caras"}
qdf = pd.DataFrame(M["quintiles"])
qdf["nombre"] = qdf["quintil"].map(NOMBRES_Q)
qdf["etq"] = qdf["sesgo_mediano"].map(lambda x: con_signo(x))
qdf["med_txt"] = qdf["precio_mediano"].map(E.pesos)
V.subtitulo("El modelo acierta en el centro del mercado y se equivoca en los extremos")
st.markdown(f"Dividimos las publicaciones en 5 grupos del mismo tamaño, de las más baratas (mediana {E.pesos(Q['1 · más baratas']['precio_mediano'])}) "
            f"a las más caras (mediana {E.pesos(Q['5 · más caras']['precio_mediano'])}), y miramos cuánto se equivoca el modelo en cada uno.")
orden_q = list(qdf["nombre"])
xq = alt.X("nombre:N", sort=orden_q, title="Grupo de publicaciones, ordenado por precio real", axis=alt.Axis(labelAngle=0, labelFontSize=15))
barraQ = alt.Chart(qdf).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, cornerRadiusBottomLeft=6, cornerRadiusBottomRight=6, size=70).encode(
    x=xq, y=alt.Y("sesgo_mediano:Q", title="Error típico del modelo", scale=alt.Scale(domain=[-0.38, 0.5]), axis=alt.Axis(format="+%")),
    color=alt.condition(alt.datum.sesgo_mediano > 0, alt.value("#fc642d"), alt.value("#006a6e")),
    tooltip=[alt.Tooltip("nombre:N", title="grupo"), alt.Tooltip("med_txt:N", title="precio mediano"),
             alt.Tooltip("sesgo_mediano:Q", format="+.1%", title="error típico con signo"), alt.Tooltip("publicaciones:Q")])
etqQ = (alt.Chart(qdf[qdf["sesgo_mediano"] > 0]).mark_text(fontSize=17, fontWeight="bold", color=E.INK, dy=-12)
        .encode(x=xq, y="sesgo_mediano:Q", text="etq:N")
        + alt.Chart(qdf[qdf["sesgo_mediano"] <= 0]).mark_text(fontSize=17, fontWeight="bold", color=E.INK, dy=14)
        .encode(x=xq, y="sesgo_mediano:Q", text="etq:N"))
cero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#484848", strokeWidth=1.5).encode(y="y:Q")
mas = alt.Chart(pd.DataFrame({"t": ["▲ Arriba: el modelo pide de más"]})).mark_text(align="left", fontSize=15, fontWeight="bold", color="#b94618").encode(
    x=alt.value(8), y=alt.value(10), text="t:N")
menos = alt.Chart(pd.DataFrame({"t": ["▼ Abajo: el modelo pide de menos"]})).mark_text(align="left", fontSize=15, fontWeight="bold", color="#006a6e").encode(
    x=alt.value(8), y=alt.value(268), text="t:N")
grafico((barraQ + etqQ + cero + mas + menos).properties(height=400))
V.nota("mirar", "Cómo leer este gráfico",
       "Cada barra es un quinto del mercado. Si la barra está cerca del cero, el modelo acierta. Si va hacia arriba (naranja), sugiere un precio más alto que el real; "
       "si va hacia abajo (verde azulado), más bajo.")
V.nota("dato", "Qué significa",
       "En el medio del mercado el error es chico. En los extremos el modelo «achata» los precios hacia el centro: sube un poco las publicaciones baratas y baja las de lujo. "
       "Lo que distingue un departamento de lujo de uno común —la vista, el diseño, las fotos— no está en las columnas que tenemos.")

# ---- En qué se fija
imp = pd.DataFrame(M["importancia"]).head(8)
imp["columna_es"] = imp["columna"].map(lambda c: E.COLUMNA_ES.get(c, c))
imp["txt"] = imp["aumento_MAE"].map(lambda x: "+" + E.pesos(x))
V.subtitulo("En qué se fija el modelo: primero el tamaño, después la ubicación")
top3 = list(imp["columna_es"].head(3))
barraI = alt.Chart(imp).mark_bar(cornerRadiusEnd=6, size=26).encode(
    y=alt.Y("columna_es:N", sort=list(imp["columna_es"]), title=None, axis=alt.Axis(labelFontSize=15, labelLimit=260, ticks=False, minExtent=200)),
    x=alt.X("aumento_MAE:Q", title="Cuánto se equivocaría de más el modelo (por noche) si le tapáramos esa información",
            axis=alt.Axis(labelExpr=E.EJE_PESOS), scale=alt.Scale(domain=[0, 7600])),
    color=alt.condition(alt.FieldOneOfPredicate(field="columna_es", oneOf=top3), alt.value(E.PRIMARIO), alt.value(E.GRIS)),
    tooltip=[alt.Tooltip("columna_es:N", title="información"), alt.Tooltip("txt:N", title="error extra")])
etqI = alt.Chart(imp).mark_text(align="left", dx=7, fontSize=15, fontWeight="bold", color=E.INK).encode(
    y=alt.Y("columna_es:N", sort=list(imp["columna_es"])), x="aumento_MAE:Q", text="txt:N")
grafico((barraI + etqI).properties(height=330))

with st.expander("Detalle técnico: cómo se entrenó y se validó el modelo"):
    st.markdown(f"""
**Qué predice y con qué métrica.** Regresión sobre `log(price)` (por la asimetría), pero toda métrica se calcula **en pesos**,
volviendo con `exp()`. Métrica principal: **error absoluto medio (MAE) en pesos**: se lee directo («me equivoco en $X por noche»)
y no lo dominan unos pocos casos extremos. Se reportan además el error relativo `|predicho − real| / real` y el R².

**El piso.** Predecir siempre la mediana de train: MAE {E.pesos(comp.iloc[0]['MAE'])} en validación, {E.pesos(T['piso']['MAE'])} en test.

**Validación.** Test del 20 % separado **por ubicación** (`GroupShuffleSplit`): {E.entero(D['filas_en_ubic_compartida'])} publicaciones
comparten coordenadas exactas con otra (hasta {D['grupo_max']} en un mismo punto) y ahí el precio varía menos
(desvío {E.num(D['desvio_log_dentro_ubic'])} contra {E.num(D['desvio_log_total'])}). Dentro de train, `GroupKFold` de 5 pliegues con el
mismo criterio. Al azar vs. por ubicación (regresión lineal): {E.pesos(M['validacion']['azar']['MAE'])} contra
{E.pesos(M['validacion']['ubicacion']['MAE'])}: diferencia menor al desvío.

**Comparación (validación cruzada por ubicación, mismo pipeline para todos).**
""")
    tabla = comp.assign(**{"Modelo": comp["modelo"], "MAE en pesos": comp["MAE"].map(E.pesos), "± desvío": comp["desvio"].map(E.pesos),
                           "error rel. mediano": comp["err_rel_mediano"].map(E.pct), "R² (log)": comp["R2_log"].map(E.num)})
    st.dataframe(tabla[["Modelo", "MAE en pesos", "± desvío", "error rel. mediano", "R² (log)"]], hide_index=True, width="stretch")
    gr = M["grilla"]
    st.markdown(f"""
**El elegido y su ajuste.** Regla declarada antes de mirar: un modelo complejo entra solo si le gana al lineal por más que el desvío.
Boosting y bosque lo hacen y empatan entre sí; se elige **gradient boosting** (`HistGradientBoostingRegressor`): más rápido, más liviano
y maneja categorías y faltantes. Grilla de {gr['combinaciones']} combinaciones optimizando MAE en pesos: `learning_rate={gr['mejor']['learning_rate']}`,
`max_iter={gr['mejor']['max_iter']}`, `max_leaf_nodes={gr['mejor']['max_leaf_nodes']}`, `min_samples_leaf={gr['mejor']['min_samples_leaf']}`.
Las 5 mejores quedan dentro de {E.pesos(gr['top'][4]['MAE'] - gr['top'][0]['MAE'])} entre sí: empatadas.

**Pipeline.** `ReglasDeDominio` (nulos con reglas del análisis) → `TamanoRelativo` (personas por dormitorio, baños por persona, monoambiente)
→ `PiletaPorBarrio` → `PrecioLocal` (mediana de log precio de los 15 vecinos de train más cercanos, calculada fuera de pliegue para que nadie
sea vecino de sí mismo) → boosting.

**Test, una sola vez.** MAE **{E.pesos(T['modelo']['MAE'])}** (piso {E.pesos(T['piso']['MAE'])}), error relativo mediano
**{E.pct(T['modelo']['err_rel_mediano'])}**, R² {E.num(T['modelo']['R2_log'], 3)} en log y {E.num(T['modelo']['R2_pesos'], 3)} en pesos.
Validación y test coinciden: no hubo fuga.

**Error relativo mediano por quinto.** {" · ".join(f"{q['quintil'].split(' ')[0]}: {E.pct(q['err_rel_mediano'])}" for q in M['quintiles'])}.

**Importancia por permutación.** Cuánto sube el MAE en test al mezclar al azar cada columna; el gráfico de arriba muestra las 8 primeras.
""")
st.divider()

# =============================================================== 5 · EXPLORÁ
V.seccion("5 · EXPLORÁ", "explora", "Explorá las publicaciones y lo que dijo el modelo de cada una",
          "Un mapa de la Ciudad con cada publicación. Elegí qué querés ver y filtrá por barrio, tipo y tamaño.")
V.pasos([
    ("Elegí qué pintar", "El control «Color» cambia lo que dicen los colores: el precio real, el precio que estimó el modelo o dónde se equivocó."),
    ("Filtrá", "Elegí uno o más barrios para acercarte, el tipo de alojamiento y la cantidad de huéspedes. Los números de arriba se actualizan."),
    ("Seleccioná una zona", "Arrastrá sobre el mapa para quedarte con una zona: el gráfico de la derecha muestra solo esas publicaciones. Doble clic borra la selección."),
])


OPC_BARRIOS = sorted(PUB["neighbourhood_cleansed"].unique())
OPC_TIPOS = list(E.ROOM_TYPE.domain)


def _todos_es_ninguno(clave, opciones):
    """Elegir «Select all» equivale a no filtrar: vuelve al estado «Todos», en vez de dejar todas las opciones marcadas."""
    if len(st.session_state[clave]) == len(opciones):
        st.session_state[clave] = []


@st.fragment
def explora():
    """Los controles de Explorá vuelven a correr solo esta sección, no toda la página."""
    f1, f2 = st.columns(2)
    barrios_sel = f1.multiselect("Barrios", OPC_BARRIOS, placeholder="Todos los barrios", key="sel_barrios",
                                 on_change=_todos_es_ninguno, args=("sel_barrios", OPC_BARRIOS))
    st.session_state.setdefault("sel_tipos", ["Entire home/apt", "Private room"])
    tipos_sel = f2.multiselect("Tipo de alojamiento", OPC_TIPOS,
                               format_func=lambda t: E.TIPO_ES[t], placeholder="Todos los tipos", key="sel_tipos",
                               on_change=_todos_es_ninguno, args=("sel_tipos", OPC_TIPOS))
    f3, f4 = st.columns(2)
    cap_sel = f3.slider("Capacidad (huéspedes)", 1, int(PUB["accommodates"].max()), (1, int(PUB["accommodates"].max())))
    color_por = f4.radio("Color: ¿qué querés ver?", ["Precio real", "Precio estimado", "Acierto del modelo"], horizontal=True,
                         help="Precio real: lo que cobra la publicación. Precio estimado: lo que sugiere el modelo. "
                              "Acierto del modelo: si el modelo estimó cerca o lejos del precio real.")

    vista = PUB[PUB["accommodates"].between(*cap_sel)]
    if barrios_sel:
        vista = vista[vista["neighbourhood_cleansed"].isin(barrios_sel)]
    if tipos_sel:
        vista = vista[vista["room_type"].isin(tipos_sel)]

    if vista.empty:
        st.info("No hay publicaciones con esos filtros.")
        return
    V.cifras([
        (E.entero(len(vista)), "publicaciones con estos filtros"),
        (E.pesos(vista["price"].median()), "precio mediano por noche"),
        (E.pct(vista["error_rel"].abs().median()), "error típico del modelo"),
    ], cols=3, centrar=True)

    zona = alt.selection_interval(name="zona", encodings=["x", "y"])
    # Color en pocas clases FIJAS (no cambian con los filtros), para que cada color responda una pregunta.
    if color_por == "Acierto del modelo":
        expr_clase = E.expr_clases("datum.error", E.CORTES_ERROR, E.CLASES_ERROR)

        def crear_color(leyenda):
            return alt.Color("clase:N", title="Acierto del modelo", sort=E.CLASES_ERROR,
                             scale=alt.Scale(domain=E.CLASES_ERROR, range=E.COLORES_ERROR),
                             legend=alt.Legend(orient="bottom", direction="vertical", titleLimit=400, labelLimit=300) if leyenda else None)
    else:
        campo = "datum.precio" if color_por == "Precio real" else "datum.pred"
        expr_clase = E.expr_clases(campo, CORTES_PRECIO, CLASES_PRECIO)

        def crear_color(leyenda):
            return alt.Color("clase:N", title=f"{color_por} por noche (de más barato a más caro)",
                             sort=CLASES_PRECIO, scale=alt.Scale(domain=CLASES_PRECIO, range=E.COLORES_PRECIO),
                             legend=alt.Legend(orient="bottom", direction="vertical", columns=1, titleLimit=400, labelLimit=300) if leyenda else None)
    detalle = [alt.Tooltip("barrio:N"), alt.Tooltip("tipo:N"), alt.Tooltip("huespedes:Q", title="huéspedes"),
               alt.Tooltip("dormitorios:Q"), alt.Tooltip("pileta_txt:N", title="pileta"),
               alt.Tooltip("precio_txt:N", title="precio real"),
               alt.Tooltip("pred_txt:N", title="precio que sugiere el modelo"),
               alt.Tooltip("error_txt:N", title="error"), alt.Tooltip("conjunto:N", title="predicción hecha en")]
    # Datos livianos: nombres cortos, números redondeados; los textos del tooltip los arma Vega.
    datos = pd.DataFrame({
        "barrio": vista["neighbourhood_cleansed"], "tipo": vista["room_type"].map(E.TIPO_ES), "huespedes": vista["accommodates"],
        "dormitorios": vista["bedrooms"].fillna(0).astype(int), "pileta": vista["has_pool"].astype(int),
        "precio": vista["price"].round(0), "pred": vista["pred"].round(0), "error": vista["error_rel"].round(3),
        "conjunto": vista["conjunto"].str.split(" ").str[0],
        "lon": vista["longitude"].round(5), "lat": vista["latitude"].round(5)})

    def con_calculos(df):
        return alt.Chart(df).transform_calculate(
            precio_txt=E.EJE_PESOS.replace("datum.value", "datum.precio"),
            pred_txt=E.EJE_PESOS.replace("datum.value", "datum.pred"),
            error_txt="(datum.error > 0 ? '+' : '') + format(datum.error, '.0%')",
            pileta_txt="datum.pileta ? 'sí' : 'no'",
            lx="log(datum.precio) / LN10", ly="log(datum.pred) / LN10").transform_calculate(clase=expr_clase)

    base = con_calculos(datos)
    # Zoom: el menú de barrios fija el dominio de las escalas x (longitud) e y (latitud).
    dom_lon, dom_lat = MP.encuadre(BARRIOS_GEO, barrios_sel)
    esc_lon = alt.Scale(domain=dom_lon, zero=False, nice=False)
    esc_lat = alt.Scale(domain=dom_lat, zero=False, nice=False)
    ex = alt.X("lon:Q", scale=esc_lon, axis=None)
    ey = alt.Y("lat:Q", scale=esc_lat, axis=None)
    fondo = alt.Chart(MP.mosaicos(dom_lon, dom_lat)).mark_image(aspect=False, clip=True).encode(
        x=alt.X("lon0:Q", scale=esc_lon, axis=None), x2="lon1:Q",
        y=alt.Y("lat1:Q", scale=esc_lat, axis=None), y2="lat0:Q", url="url:N")
    lineas = BARRIOS_GEO.assign(elegido=BARRIOS_GEO["barrio"].isin(barrios_sel))
    limites = alt.Chart(lineas).mark_line(clip=True, strokeWidth=0.9).encode(
        x=ex, y=ey, detail="anillo:N", order="orden:Q",
        color=alt.condition("datum.elegido", alt.value("#222222"), alt.value("#9e9e9e")))
    capas = [fondo, limites]
    if barrios_sel:
        nombres = (BARRIOS_GEO[BARRIOS_GEO["barrio"].isin(barrios_sel)].groupby("barrio")[["lon", "lat"]].mean().reset_index())
        capas.append(alt.Chart(nombres).mark_text(fontSize=14, fontWeight="bold", color="#222", clip=True,
                                                  stroke="white", strokeWidth=4, strokeOpacity=0.85).encode(x=ex, y=ey, text="barrio:N"))
        capas.append(alt.Chart(nombres).mark_text(fontSize=14, fontWeight="bold", color="#222", clip=True).encode(x=ex, y=ey, text="barrio:N"))
    # El encuadre (mapa.encuadre) tiene la proporción de un mapa real: el mapa se dibuja cuadrado, con el mismo largo
    # de píxeles en los dos lados, y el gráfico de la derecha ocupa el resto del ancho.
    ALTO = 600
    agrupado = len(datos) > UMBRAL_PUNTOS
    if agrupado:
        # Panorama: con muchas publicaciones, una grilla de celdas en vez de un punto por publicación.
        n_celdas = 70
        paso_lon = (dom_lon[1] - dom_lon[0]) / n_celdas
        paso_lat = (dom_lat[1] - dom_lat[0]) / n_celdas
        celdas = (alt.Chart(datos)
                  .transform_calculate(cx=f"floor(datum.lon / {paso_lon})", cy=f"floor(datum.lat / {paso_lat})")
                  .transform_aggregate(n="count()", precio="median(precio)", pred="median(pred)",
                                       error="median(error)", groupby=["cx", "cy"])
                  .transform_calculate(lon=f"(datum.cx + 0.5) * {paso_lon}", lat=f"(datum.cy + 0.5) * {paso_lat}",
                                       precio_txt=E.EJE_PESOS.replace("datum.value", "datum.precio"),
                                       pred_txt=E.EJE_PESOS.replace("datum.value", "datum.pred"),
                                       error_txt="(datum.error > 0 ? '+' : '') + format(datum.error, '.0%')")
                  .transform_calculate(clase=expr_clase)
                  .mark_square(size=(ALTO / n_celdas) ** 2 * 1.25, clip=True)
                  .encode(x=ex, y=ey, color=alt.condition(zona, crear_color(True), alt.value(E.CLARO)),
                          opacity=alt.Opacity("n:Q", scale=alt.Scale(domain=[1, 10], range=[0.35, 1], clamp=True), legend=None),
                          tooltip=[alt.Tooltip("n:Q", title="publicaciones en la celda"),
                                   alt.Tooltip("precio_txt:N", title="precio real mediano"),
                                   alt.Tooltip("pred_txt:N", title="precio estimado mediano"),
                                   alt.Tooltip("error_txt:N", title="error mediano del modelo")])
                  .add_params(zona))
        capa_datos, titulo = celdas, "Panorama: cada cuadrito agrupa las publicaciones de esa zona"
    else:
        capa_datos = base.mark_circle(size=34, opacity=0.9, clip=True).encode(
            x=ex, y=ey, color=alt.condition(zona, crear_color(True), alt.value(E.CLARO)), tooltip=detalle).add_params(zona)
        titulo = "Dónde está cada publicación"
    mapa = alt.layer(*capas[:2], capa_datos, *capas[2:]).properties(width=ALTO, height=ALTO, title=titulo)

    # Los dos gráficos van lado a lado y ocupan todo el ancho. La zona que se arrastra en el mapa filtra el de la derecha.
    clave_mapa = f"mapa_{abs(hash((tuple(barrios_sel), tuple(tipos_sel), cap_sel)))}"
    fila = st.container(horizontal=True, gap="medium")
    cm, cs = fila.container(width=ALTO), fila.container(width="stretch")
    with cm:
        evento = grafico(mapa, on_select="rerun", key=clave_mapa)
    try:
        rango = evento.selection["zona"]
    except (KeyError, AttributeError, TypeError):
        rango = None
    datos_z = datos
    if rango and rango.get("lon") and rango.get("lat"):
        recorte = datos[datos["lon"].between(*sorted(rango["lon"])) & datos["lat"].between(*sorted(rango["lat"]))]
        if len(recorte):
            datos_z = recorte
    base_z = con_calculos(datos_z)
    subtitulo = (f"Zona elegida en el mapa: {E.entero(len(datos_z))} publicaciones" if len(datos_z) < len(datos)
                 else f"Todas las publicaciones de los filtros ({E.entero(len(datos))})")

    # Real vs. sugerido, en log10 de pesos.
    lim = list(np.log10([datos[["precio", "pred"]].min().min() * 0.9, datos[["precio", "pred"]].max().max() * 1.1]))
    marcas = [float(v) for v in np.log10([20_000, 30_000, 50_000, 100_000, 200_000, 400_000, 800_000]) if lim[0] <= v <= lim[1]]
    sx = alt.Scale(domain=lim, zero=False, nice=False)
    eje = dict(labelExpr=E.EJE_PESOS_LOG10, values=marcas)
    diag = alt.Chart(pd.DataFrame({"v": lim})).mark_line(color=E.MARCA, strokeWidth=2.5, strokeDash=[6, 4]).encode(
        x=alt.X("v:Q", scale=sx), y=alt.Y("v:Q", scale=sx))
    if agrupado and len(datos_z) > UMBRAL_PUNTOS:
        disp = (base_z
                .transform_bin("bx", "lx", bin=alt.Bin(step=0.04)).transform_bin("by", "ly", bin=alt.Bin(step=0.04))
                .transform_aggregate(n="count()", precio="median(precio)", pred="median(pred)",
                                     error="median(error)", groupby=["bx", "bx_end", "by", "by_end"])
                .transform_calculate(clase=expr_clase,
                                     precio_txt=E.EJE_PESOS.replace("datum.value", "datum.precio"),
                                     pred_txt=E.EJE_PESOS.replace("datum.value", "datum.pred"))
                .mark_rect().encode(
                    x=alt.X("bx:Q", title="Precio real", scale=sx, axis=alt.Axis(**eje)), x2="bx_end:Q",
                    y=alt.Y("by:Q", title="Precio que sugiere el modelo", scale=sx, axis=alt.Axis(**eje)), y2="by_end:Q",
                    color=crear_color(False),
                    opacity=alt.Opacity("n:Q", scale=alt.Scale(type="log", domain=[1, 50], range=[0.35, 1], clamp=True), legend=None),
                    tooltip=[alt.Tooltip("n:Q", title="publicaciones"),
                             alt.Tooltip("precio_txt:N", title="precio real (mediana)"),
                             alt.Tooltip("pred_txt:N", title="precio sugerido (mediana)")]))
    else:
        disp = base_z.mark_circle(size=30, opacity=0.85).encode(
            x=alt.X("lx:Q", title="Precio real", scale=sx, axis=alt.Axis(**eje)),
            y=alt.Y("ly:Q", title="Precio que sugiere el modelo", scale=sx, axis=alt.Axis(**eje)),
            color=crear_color(False), tooltip=detalle)
    with cs:
        grafico((disp + diag).properties(width="container", height=ALTO, title=alt.TitleParams(
            "Precio real vs. sugerido (sobre la línea: pide de más)", subtitle=subtitulo, subtitleFontSize=14, subtitleColor="#767676")))
    if agrupado:
        st.info(f"Con más de {E.entero(UMBRAL_PUNTOS)} publicaciones el mapa las agrupa en cuadritos. "
                "Elegí uno o más barrios (o achicá los filtros) para ver cada publicación con lo que dijo el modelo.")
    V.nota("mirar", "Cómo usar el mapa",
           "Cada cuadradito (o cada punto, cuando hay pocas publicaciones) es una zona o una publicación, y su color responde la "
           "pregunta que elegiste en «Color». Pasá el mouse para ver el detalle de cada caso, incluido lo que sugirió el modelo. "
           "Para quedarte con una zona, arrastrá un rectángulo sobre el mapa: el gráfico de la derecha pasa a mostrar solo esas "
           "publicaciones. Un doble clic borra la selección.")
    V.nota("mirar", "Cómo leer el gráfico de la derecha",
           "Cada punto compara lo que cobra una publicación (eje horizontal) con lo que sugirió el modelo (eje vertical). Si cae "
           "sobre la línea punteada, el modelo acertó; arriba de la línea, pidió de más; abajo, pidió de menos. La escala es "
           "logarítmica: así se ven juntos los alquileres baratos y los de lujo. Donde hay muchas publicaciones, los cuadritos "
           "más oscuros indican más concentración.")
    V.nota("dato", "Qué nos dicen",
           "Alterná «Color» entre precio real y precio estimado: si el modelo aprendió bien, los dos mapas se parecen. Con "
           "«Acierto del modelo» ves dónde se equivoca: en naranja, las zonas donde pide de más y, en verde azulado, donde pide de "
           "menos. Probá acercarte a un barrio y comparar.")
    st.caption("Las predicciones de entrenamiento las hizo un modelo que no había visto esa publicación; las de examen, el modelo "
               "final. " + MP.ATRIBUCION + ".")


explora()
st.divider()

# =============================================================== 6 · PROBALO VOS
V.seccion("6 · PROBALO VOS", "proba", "Cargá un departamento y mirá qué precio sugiere el modelo",
          "A la izquierda, los datos de tu departamento. A la derecha, el precio sugerido, que se recalcula con cada cambio. "
          "Pasá el mouse por el ícono ⓘ de cada campo para ver qué significa.")
R = M["referencia"]
rg = R["rangos"]
CLAVE_AM = {en: f"am_{i}" for i, (_, en, _, _) in enumerate(CM.TODAS)}
CLAVE_MOD = {col: f"mod_{col}" for col, *_ in CM.MODELO}
DEFECTO = {**{CLAVE_AM[en]: d for _, en, _, d in CM.TODAS}, **{CLAVE_MOD[c]: d for c, _, d, _ in CM.MODELO}}


def marcar(modo):
    """Botones: 'todas', 'ninguna' o 'tipicas' (las que tiene al menos el 45 % de las publicaciones)."""
    for clave, defecto in DEFECTO.items():
        st.session_state[clave] = modo == "todas" or (modo == "tipicas" and defecto)


# Cuántas publicaciones tienen cada cantidad de comodidades: pesos de la regresión isotónica.
PESO_AMEN = PUB["amenities_count"].value_counts()


def precio_monotono(caso):
    """Regla de la aplicación (el modelo no cambia): a igualdad de lo demás, más comodidades nunca dan un precio
    menor. Se calcula la curva del modelo de 0 al máximo de comodidades para este caso y se la reemplaza por la
    curva creciente más cercana (regresión isotónica), pesando cada cantidad por cuántas publicaciones la tienen:
    donde el modelo vio pocos casos, su ruido pesa poco."""
    grilla = np.arange(0, int(rg["amenities_count"]["max"]) + 1)
    filas = pd.concat([caso] * len(grilla), ignore_index=True).assign(amenities_count=grilla)
    log_p = MOD.predict(filas)
    pesos = PESO_AMEN.reindex(grilla, fill_value=0).to_numpy() + 1
    curva = IsotonicRegression(increasing=True).fit(grilla, log_p, sample_weight=pesos)
    amen = int(caso["amenities_count"].iloc[0])
    return float(np.exp(log_p[amen])), float(np.exp(curva.predict([amen])[0]))


@st.fragment
def proba():
    """Sin formulario: cada cambio recalcula al instante, y solo corre esta sección."""
    izq, der = st.columns([1, 1], gap="medium")

    # ------------------------------------------------ columna izquierda: los datos
    with izq:
        a1, a2 = st.columns(2)
        barrio = a1.selectbox("Barrio", sorted(R["barrios"], key=lambda b: -R["barrios"][b]["n"]),
                              help="Barrio de CABA. La ubicación del caso se toma como el centro del barrio; con ella el "
                                   "modelo mira el precio de las 15 publicaciones más cercanas.")
        tipo = a2.selectbox("Tipo de alojamiento", list(R["room_types"]), format_func=lambda t: E.TIPO_ES[t],
                            help="Departamento o casa entera: el huésped tiene la unidad para él solo. "
                                 "Habitación privada: un cuarto propio, compartiendo el resto con el anfitrión u otros. "
                                 "Habitación de hotel: cuarto en un hotel u hostel. "
                                 "Habitación compartida: comparte el cuarto con otras personas.")
        b1, b2, b3 = st.columns(3)
        huesp = b1.number_input("Huéspedes", int(rg["accommodates"]["min"]), int(rg["accommodates"]["max"]), 2,
                                help="Cantidad máxima de personas que pueden alojarse.")
        dorm = b2.number_input("Dormitorios", 0, int(rg["bedrooms"]["max"]), 1,
                               help="Ambientes cerrados para dormir. 0 = monoambiente: la cama está en el mismo ambiente que el living.")
        noches = b3.number_input("Noches mínimas", int(max(rg["minimum_nights"]["min"], 1)), int(rg["minimum_nights"]["max"]), 2,
                                 help="Estadía mínima que exige la publicación. Con 28 o más es un alquiler mensual: en los "
                                      "datos esas publicaciones cobran bastante menos por noche.")
        c1, c2 = st.columns(2)
        banos = c1.number_input("Baños", 0.0, float(rg["bathrooms"]["max"]), 1.0, step=0.5, format="%.1f",
                                help="1 = baño completo: inodoro, lavatorio y ducha o bañera. 0,5 = medio baño o toilette: "
                                     "inodoro y lavatorio, sin ducha. Por ejemplo, 1,5 = un baño completo más un toilette.")
        uso_bano = c2.segmented_control("Uso del baño", ["Privado", "Compartido"], default="Privado",
                                        help="Privado: solo para el huésped. Compartido: se comparte con el anfitrión u "
                                             "otros huéspedes (típico de habitaciones privadas).")
        bano_comp = uso_bano == "Compartido"

        # ------------------------------------------------ comodidades
        for clave, defecto in DEFECTO.items():
            st.session_state.setdefault(clave, defecto)
        st.markdown("**Comodidades que más pesan en el precio**")
        cols = st.columns(2)
        for i, (col, nombre, _, ayuda) in enumerate(CM.MODELO):
            cols[i % 2].checkbox(nombre, key=CLAVE_MOD[col], help=ayuda)
        n_extra = sum(st.session_state[c] for c in CLAVE_AM.values())
        with st.expander(f"Otras comodidades (opcional) · {n_extra} marcadas de {len(CM.TODAS)}"):
            st.caption("Wifi, heladera, TV, plancha… Solo suman a la cantidad total de comodidades. Ya vienen marcadas las más comunes.")
            k1, k2, k3, _ = st.columns([1, 1, 1, 1.4])
            k1.button("Típicas", on_click=marcar, args=("tipicas",), use_container_width=True,
                      help="Marca las 31 que tiene al menos el 45 % de las publicaciones (una publicación típica lista 34). "
                           "Todas / Ninguna incluyen también las comodidades de arriba.")
            k2.button("Todas", on_click=marcar, args=("todas",), use_container_width=True)
            k3.button("Ninguna", on_click=marcar, args=("ninguna",), use_container_width=True)
            for categoria, items in CM.CATEGORIAS.items():
                n_cat = sum(st.session_state[CLAVE_AM[en]] for en, _, _ in items)
                with st.expander(f"{categoria} · {n_cat} de {len(items)}"):
                    cols = st.columns(3)
                    for i, (en, es, _) in enumerate(items):
                        cols[i % 3].checkbox(es, key=CLAVE_AM[en], help=CM.ayuda(en))

    # Igual que el pipeline: amenities_count = cantidad de comodidades (las del modelo + las otras).
    flags = {col: bool(st.session_state[CLAVE_MOD[col]]) for col, *_ in CM.MODELO}
    amen = sum(flags.values()) + sum(st.session_state[c] for c in CLAVE_AM.values())

    avisos = []
    for nombre, valor, col in [("huéspedes", huesp, "accommodates"), ("dormitorios", dorm, "bedrooms"),
                               ("baños", banos, "bathrooms"), ("noches mínimas", noches, "minimum_nights"),
                               ("comodidades", amen, "amenities_count")]:
        if valor > rg[col]["p99"] or valor < rg[col]["p01"]:
            avisos.append(f"<b>{nombre} = {valor:g}</b> está fuera de lo que tiene el 98 % de las publicaciones "
                          f"({rg[col]['p01']:g} a {rg[col]['p99']:g}): el modelo vio muy pocos casos así.")
    if amen > rg["amenities_count"]["max"]:
        avisos.append(f"Ninguna publicación de train tiene más de {rg['amenities_count']['max']:g} comodidades: el modelo usa {rg['amenities_count']['max']:g}.")
        amen = int(rg["amenities_count"]["max"])
    if dorm > huesp:
        avisos.append("Hay más dormitorios que huéspedes: es una combinación rara en los datos.")
    if R["barrios"][barrio]["n"] < 30:
        avisos.append(f"En {barrio} hay solo {R['barrios'][barrio]['n']} publicaciones en train: la estimación es menos firme.")
    if R["room_types"][tipo] < 200:
        avisos.append(f"«{E.TIPO_ES[tipo]}» tiene solo {R['room_types'][tipo]} publicaciones en train.")

    caso = pd.DataFrame([{
        "accommodates": huesp, "bathrooms": banos, "bedrooms": dorm, "amenities_count": amen,
        "minimum_nights": noches, "latitude": R["barrios"][barrio]["lat"], "longitude": R["barrios"][barrio]["lon"],
        **flags, "bathrooms_shared": bano_comp, "room_type": tipo, "neighbourhood_cleansed": barrio}])
    precio_modelo, precio = precio_monotono(caso)
    I = M["intervalo"]
    tramo = int(np.clip(np.searchsorted(I["cortes"], precio) - 1, 0, len(I["p10"]) - 1))
    bajo, alto = precio * I["p10"][tramo], precio * I["p90"][tramo]

    # ------------------------------------------------ columna derecha: el resultado (queda fija al scrollear)
    with der:
        with st.container(key="caja_resultado"):
            V.html(f'<div class="resultado"><div class="et">Precio sugerido por noche</div><div class="precio">{E.pesos(precio)}</div>'
                   f'<div class="por">pesos argentinos · {E.TIPO_ES[tipo].lower()} en {barrio}, para {huesp} huésped{"es" if huesp != 1 else ""}</div>'
                   f'<div class="rango">8 de cada 10 publicaciones parecidas cobran entre <b>{E.pesos(bajo)}</b> y <b>{E.pesos(alto)}</b></div></div>')
            parecidas = PUB[(PUB["neighbourhood_cleansed"] == barrio) & (PUB["room_type"] == tipo) & (PUB["accommodates"] == huesp)]
            if len(parecidas) >= 5:
                tope_x = float(max(parecidas["price"].quantile(0.97), alto * 1.15))
                color_t = E.ROOM_TYPE.range[list(E.ROOM_TYPE.domain).index(tipo)]
                # Marcas del eje en "k" ($20k = $20.000) y a intervalos redondos, para que no se pisen.
                paso_x = next(p for p in (10_000, 20_000, 25_000, 50_000, 100_000, 200_000) if p >= tope_x / 6)
                eje_x = alt.Axis(labelExpr="'$' + format(datum.value / 1000, ',.0f') + 'k'", labelOverlap="greedy",
                                 values=list(range(0, int(tope_x) + 1, paso_x)))
                p_ch = alt.Chart(parecidas[parecidas["price"] <= tope_x]).mark_bar(color=color_t, opacity=0.85, binSpacing=1,
                                                                                  cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                    x=alt.X("price:Q", bin=alt.Bin(maxbins=28, extent=[0, tope_x]), title="Precio por noche (en pesos)",
                            axis=eje_x),
                    y=alt.Y("count():Q", title="Publicaciones", axis=alt.Axis(tickMinStep=1)))
                banda = alt.Chart(pd.DataFrame({"a": [bajo], "b": [alto]})).mark_rect(color=E.PRIMARIO, opacity=0.12).encode(x="a:Q", x2="b:Q")
                regla = alt.Chart(pd.DataFrame({"x": [precio]})).mark_rule(color=E.MARCA, strokeWidth=3).encode(x="x:Q")
                st.markdown(f"**Así cobran las {E.entero(len(parecidas))} publicaciones parecidas** ({E.TIPO_ES[tipo].lower()} en {barrio}, {huesp} huéspedes). "
                            "La línea negra es el precio sugerido y la franja verde azulada, el rango.")
                # Menos margen alrededor del gráfico: el rótulo del eje y las marcas quedan pegados a las barras.
                grafico((banda + p_ch + regla).properties(height=190, padding={"left": 0, "right": 4, "top": 4, "bottom": 0}))
            else:
                st.info(f"Hay menos de 5 publicaciones de {barrio}, {E.TIPO_ES[tipo].lower()} y {huesp} huéspedes para comparar.")
            for a in avisos[:3]:
                V.html(f'<div class="aviso">Atención: {a}</div>')
            if abs(precio / precio_modelo - 1) > 0.005:
                st.caption(f"El modelo solo da {E.pesos(precio_modelo)}. Con pocas comodidades su curva sube y baja donde vio pocos casos; "
                           f"la aplicación la reemplaza por la curva creciente más cercana (más comodidades nunca bajan el precio): {E.pesos(precio)}.")
    st.caption(f"Cantidad de comodidades que recibe el modelo: **{amen}** (una publicación típica lista 34). "
               "Los campos no dejan cargar valores fuera del mínimo y máximo vistos en el entrenamiento.")


proba()
st.divider()

# =============================================================== 7 · CONCLUSIONES
V.seccion("7 · CONCLUSIONES", "conclusiones", "Lo que nos llevamos",
          "Tres ideas para recordar y tres límites honestos.")
V.tarjetas([
    ("", "El tamaño sí importa", f"La cantidad de huéspedes y de dormitorios explica la mayor parte del precio: de {E.pesos(m1)} para 1 persona a {E.pesos(m8)} para 8.", "ok"),
    ("", "La ubicación importa, pero depende", "El barrio y la cercanía a otras publicaciones pesan mucho: el mismo departamento puede costar casi el triple según dónde esté.", "ok"),
    ("", "El modelo ayuda a arrancar", f"Con un error típico de {E.pct(T['modelo']['err_rel_mediano'], 0)} es un buen punto de partida para fijar el precio de la primera noche.", "ok"),
], cols=3)
V.tarjetas([
    ("", "Se equivoca en los extremos", "En los alojamientos más baratos pide de más y en los de lujo pide de menos."),
    ("", "No ve lo que ve el huésped", "Vista, diseño, fotos y estado del departamento no están en los datos, y también mueven el precio."),
    ("", "Una foto del mercado", f"Los datos son de un solo momento ({FECHA}) y son precios publicados, no necesariamente cobrados."),
], cols=3, clase="warn")

with st.expander("Glosario técnico (para quien quiera profundizar)"):
    st.markdown("""
| Término | Qué quiere decir |
|---|---|
| **MAE** (error absoluto medio) | Promedio de cuántos pesos se equivoca el modelo por noche, sin importar el signo. |
| **Error relativo** | El error como porcentaje del precio real: `\\|predicho − real\\| / real`. |
| **R²** | Qué parte de la variación de los precios logra explicar el modelo (0 = nada, 1 = todo). |
| **Escala logarítmica** | Eje donde cada marca multiplica el valor (×2, ×10) en vez de sumarlo. Sirve cuando hay precios muy distintos. |
| **Percentil P1–P99** | Dejamos afuera el 1 % más barato y el 1 % más caro. |
| **Train / test** | Datos de entrenamiento y datos de examen que el modelo nunca vio. |
| **Validación cruzada** | Entrenar y evaluar varias veces con distintos cortes de los datos, para no depender de un solo reparto. |
| **Fuga de datos** (*leakage*) | Usar información que no existiría al momento de predecir (por ejemplo, las reseñas). |
| **Gradient boosting** | Modelo que suma muchos árboles de decisión chicos, cada uno corrigiendo los errores del anterior. |
| **Airflow** | Herramienta que automatiza y programa procesos de datos (descargar, limpiar, validar). |
| **Separación estandarizada** | Cuánto se distancian dos grupos medida en desvíos estándar. |
""")

V.html(f'<div class="cierre"><h3>¿A qué precio publicar?</h3><p>Fijate en cuántos huéspedes entran, en el barrio y en qué tipo de alojamiento ofrecés: '
       f'esos tres datos explican casi todo. Empezá con el precio que sugiere el modelo, mirá el rango de publicaciones parecidas y ajustá con tu criterio.</p></div>')
st.caption(f"Ciencia de Datos · UTN FRM · 2026 · Grupo 5K09-06 · Datos: Inside Airbnb, snapshot {M['snapshot']} · "
           "Código: pipeline en Airflow, análisis (Entrega 2), modelo (Entrega 3) y esta aplicación (Entrega 4).")

V.animaciones()
