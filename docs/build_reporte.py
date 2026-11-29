"""Genera docs/reporte.pdf a partir de docs/reporte.md con el formato de la plantilla
de Reporte Técnico de la Ibero León (Times 11 pt, carta, márgenes de 2.54 cm).

Requisitos: pandoc en el PATH y `pip install weasyprint`.
Uso: python docs/build_reporte.py
"""
import re
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent
MD = DOCS / "reporte.md"
PDF = DOCS / "reporte.pdf"
ENCABEZADO = "Reporte Técnico · Plataformas y Algoritmos en Paralelo"

CSS = """
@page {
  size: letter;
  margin: 2.54cm;
  @top-right {
    content: "%(encabezado)s";
    font: italic 8.5pt "Times New Roman", "Liberation Serif", serif;
    color: #666;
    vertical-align: bottom;
    padding-bottom: 4pt;
    border-bottom: 0.6pt solid #888;
    width: 100%%;
  }
  @bottom-center {
    content: counter(page);
    font: 8.5pt "Times New Roman", "Liberation Serif", serif;
    color: #666;
  }
}
@page :first {
  @top-right { content: none; border: none; }
}
body {
  font-family: "Times New Roman", "Liberation Serif", serif;
  font-size: 11pt;
  line-height: 1.2;
  text-align: justify;
  hyphens: auto;
}
p { margin: 0 0 3pt 0; text-indent: 0.5cm; }
.portada p { text-indent: 0; margin: 0; }
.portada .tipo { font-size: 10.5pt; }
.portada h1 { font-size: 16pt; font-weight: bold; margin: 1pt 0 2pt 0; text-align: left; line-height: 1.15; }
.portada .subtitulo { font-size: 10.5pt; margin-bottom: 5pt; }
.portada .autores { font-size: 10.5pt; margin-bottom: 5pt; }
.portada .institucion { font-size: 10.5pt; line-height: 1.2; margin-bottom: 9pt; }
.portada .resumen, .portada .clave { font-size: 10pt; margin-bottom: 6pt; }
.portada { border-bottom: 1.2pt solid #000; padding-bottom: 12pt; margin-bottom: 14pt; }
h2 { font-size: 12.5pt; font-weight: bold; margin: 10pt 0 4pt 0; page-break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: normal; font-style: italic; margin: 7pt 0 3pt 0; page-break-after: avoid; }
h4 { font-size: 11pt; font-weight: normal; margin: 5pt 0 2pt 0.5cm; page-break-after: avoid; }
ul, ol { margin: 0 0 5pt 0; padding-left: 0.9cm; }
li { margin-bottom: 2pt; }
li p { text-indent: 0; }
mark { background: #ffff00; }
code { font-family: Consolas, "Liberation Mono", monospace; font-size: 9pt; }
p.pie {
  text-indent: 0; text-align: center; font-size: 9.5pt;
  margin: 3pt 0 9pt 0; page-break-after: avoid;
}
p.pie.figura { page-break-after: auto; }
p.pie.listado { text-align: left; margin-bottom: 2pt; }
p.img { text-indent: 0; text-align: center; margin: 6pt 0 0 0; page-break-after: avoid; }
p.ref { text-indent: -0.6cm; padding-left: 0.6cm; text-align: left; margin-bottom: 3pt; }
img { max-width: 100%%; }
p.conclusion-nombre { text-indent: 0; margin-bottom: 1pt; }
table {
  border-collapse: collapse; width: 100%%; font-size: 9.5pt;
  margin: 0 0 10pt 0; page-break-inside: avoid;
  border-top: 1.5pt solid #000; border-bottom: 1.5pt solid #000;
}
table.larga { page-break-inside: auto; }
th { background: #eeeeee; font-weight: bold; border-bottom: 1pt solid #000; }
th, td { padding: 2pt 5pt; text-align: left; vertical-align: top; }
td { border-bottom: 0.4pt solid #c8c8c8; }
tr:last-child td { border-bottom: none; }
td code, th code { font-size: 8.5pt; }
div.sourceCode, pre {
  background: #f5f5f5; border: 0.5pt solid #d0d0d0; border-left: 3pt solid #2b5797;
  padding: 5pt 8pt; margin: 0 0 10pt 0; page-break-inside: avoid;
}
pre, pre code { font-family: Consolas, "Liberation Mono", monospace; font-size: 8pt; line-height: 1.25; margin: 0; }
div.sourceCode pre { border: none; padding: 0; background: none; }
pre code span { color: #000; }
pre code span.co { color: #2e7d32; }
pre code span.kw, pre code span.cf { color: #00008b; }
""" % {"encabezado": ENCABEZADO}


def html_del_markdown():
    return subprocess.run(
        ["pandoc", str(MD), "-f", "markdown", "-t", "html5"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout


def ajustar(html):
    # Pies de tabla, figura y listado: "Tabla n." en negrita y texto centrado.
    html = re.sub(r"<p><strong>(Tabla|Figura|Listado) (\d+)\.</strong>",
                  lambda m: f'<p class="pie {m.group(1).lower()}"><strong>{m.group(1)} {m.group(2)}.</strong>',
                  html)
    # Imágenes: el ancho del README (width="68%") pasa a CSS.
    html = re.sub(r'<p align="center">\s*<img src="([^"]+)" width="(\d+)%"\s*/?>\s*</p>',
                  r'<p class="img"><img src="\1" style="width:\2%"></p>', html)
    # Referencias [n]: sin sangría y alineadas a la izquierda.
    html = re.sub(r"<p>\[(\d+)\]", r'<p class="ref">[\1]', html)
    # Tablas de más de 8 filas pueden partirse entre páginas; las pequeñas no.
    html = re.sub(r"<table>(.*?)</table>",
                  lambda m: ('<table class="larga">' if m.group(1).count("<tr") > 9 else "<table>") + m.group(1) + "</table>",
                  html, flags=re.S)
    # Pandoc fija anchos iguales a las columnas de tablas largas; mejor ancho automático.
    html = re.sub(r"<colgroup>.*?</colgroup>", "", html, flags=re.S)
    # Nombres de los integrantes en las conclusiones individuales.
    html = re.sub(r"<p><strong>([^<]+(?:<mark>[^<]*</mark>)?)</strong></p>",
                  r'<p class="conclusion-nombre"><strong><em>\1</em></strong></p>', html)
    return html


def main():
    from weasyprint import HTML

    cuerpo = ajustar(html_del_markdown())
    doc = f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{cuerpo}</body></html>'
    HTML(string=doc, base_url=str(DOCS)).write_pdf(str(PDF))
    print(f"PDF generado: {PDF}")


if __name__ == "__main__":
    main()
