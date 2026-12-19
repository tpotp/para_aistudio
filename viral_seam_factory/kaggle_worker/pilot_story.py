from __future__ import annotations

import asyncio
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


TITLE = "El gato auditor y el caso de la vienesa desaparecida | Historia animada"
HOOK = "El gato investigó quién se comió la vienesa... y encontró su propia huella."
VOICE = "es-CL-LorenzoNeural"

STORY = """
En el departamento de la señora Elena había una regla escrita con plumón en la puerta del refrigerador: cada persona podía guardar sus colaciones, pero nadie podía desaparecer la última vienesa sin dejar una nota. La regla parecía exagerada hasta el martes en que la vienesa desapareció. La señora Elena dejó el refrigerador abierto, miró el estante vacío y preguntó quién había sido. El perro Pipo levantó las dos orejas. La cobaya Miga dejó de empujar una bolita. Y el gato Nilo, que estaba sentado junto a una caja de cartón, se puso a limpiar una pata con una concentración sospechosa.

Nilo no era un gato cualquiera. En su imaginación era el auditor oficial de la casa: examinaba bolsas, inspeccionaba cajas y revisaba que cada cojín estuviera en el lugar correcto. Para él, la desaparición de una vienesa no era un simple problema de colación. Era un caso. Sacó de su caja una libreta diminuta, tomó un lápiz mordido y escribió en letras enormes: «Caso número uno: el misterio de la vienesa». Después dibujó un signo de interrogación tan grande que ocupó toda la página. Pipo preguntó si eso contaba como evidencia. Nilo respondió que todavía no, pero que podía llegar a contar.

El primer sospechoso fue Pipo, porque el perro había estado cerca de la cocina. Nilo midió la distancia entre la cama de Pipo y el refrigerador usando pasos de gato. Anotó nueve pasos, aunque en la segunda medición le salieron once. Pipo explicó que había ido a buscar agua, no comida. Como prueba mostró su plato, que seguía lleno. Nilo olfateó el plato con seriedad, se sentó encima de la libreta y concluyó que un plato lleno no demostraba nada. Pipo preguntó qué demostraba entonces. Nilo dijo que demostraba que el plato estaba lleno. Miga anotó la respuesta en una hoja aparte para no olvidarla.

La segunda pista estaba en el piso: una línea de migas que iba desde la cocina hasta el pasillo. Nilo siguió las migas con su lupa de juguete. Cada vez que encontraba una, la marcaba con una flecha. La primera flecha apuntó hacia la puerta. La segunda apuntó hacia el baño. La tercera apuntó directamente a la nariz de Pipo. El perro estornudó y la miga salió volando hasta aterrizar sobre la cabeza de Nilo. El gato declaró que aquello era una interferencia del sospechoso. Miga dijo que también podía ser una miga que había caído en el lugar equivocado. Nilo guardó silencio unos segundos y agregó esa posibilidad a la libreta con letra mucho más pequeña.

Para avanzar, convocaron al Comité Secreto de la Cocina. El comité se reunió bajo la mesa, porque desde ahí podían mirar la puerta del refrigerador sin ser vistos. Pipo ocupó el cargo de guardia. Miga fue nombrada especialista en migas. Nilo se nombró presidente, secretario y jefe de la investigación. La señora Elena, que pasaba por la cocina, preguntó por qué había una reunión debajo de la mesa. Los tres respondieron que estaban revisando una filtración. Elena miró el techo, vio que estaba seco y siguió caminando. Nilo anotó: «La dueña sabe algo, pero no hizo preguntas». Miga aclaró que la señora solo había preguntado por la mesa. Esa diferencia quedó registrada como debate pendiente.

El plan de vigilancia comenzó esa noche. Pipo se escondió detrás de la cortina, aunque su cola quedó afuera y se movía cada vez que escuchaba un ruido. Miga observó desde una caja de zapatos con dos agujeros. Nilo se instaló en una bolsa de papel, convencido de que era invisible. A las once y cuarto, el refrigerador hizo un clic. Los tres saltaron al mismo tiempo. Pipo cayó sentado, Miga se escondió dentro de su propio túnel y Nilo salió de la bolsa con una asa puesta como sombrero. No había nadie en la cocina. Solo se había encendido el motor del refrigerador. Nilo anotó la hora y dibujó el sonido como una nube con rayos.

El comité decidió recrear la escena para saber qué había pasado antes del clic. Pipo hizo de refrigerador, porque era el más grande. Miga fue la vienesa y se escondió detrás de una servilleta. Nilo narró cada movimiento como si estuviera en un documental: «El sospechoso se acerca lentamente al estante. Mira a ambos lados. Calcula la altura». Pipo intentó abrir una puerta imaginaria, pero la cola se le enredó en una silla. Miga salió corriendo con la servilleta encima como capa. Nilo pausó la recreación y pidió que todos volvieran a sus marcas. A la tercera repetición, descubrieron que nadie recordaba el orden original. Pipo había cambiado de lugar, Miga estaba en una caja distinta y Nilo se había quedado dormido dentro de la bolsa. El comité concluyó que una recreación ayuda a ordenar ideas, pero no sirve si los actores improvisan demasiado.

Al día siguiente revisaron las cámaras imaginarias que Nilo había instalado en su cabeza. La primera cámara mostraba a Pipo durmiendo. La segunda mostraba a Miga corriendo en su rueda. La tercera mostraba una silueta pequeña cruzando la cocina de madrugada. Nilo acercó la lupa a la página. La silueta tenía orejas triangulares, una cola larga y una mancha blanca en el pecho. Pipo miró a Nilo. Miga miró a Nilo. Nilo miró hacia atrás, como si hubiera alguien detrás de él. Luego dijo que esa figura podía ser cualquier gato. Miga preguntó cuántos gatos vivían en la casa. Nilo contestó que la pregunta era técnicamente irrelevante.

La investigación tomó un giro cuando encontraron una lata vacía debajo del sillón. Nilo la olfateó, Pipo la empujó con la nariz y Miga la hizo rodar hasta el pasillo. La lata llevaba pegada una etiqueta que decía «premio para después». Nilo aseguró que jamás había visto esa lata. En ese momento, desde su collar cayó un papel doblado. Era una nota escrita por él mismo: «Guardar la última vienesa para la misión especial». Nilo leyó la nota tres veces. La primera vez dijo que la letra se parecía a la suya. La segunda vez dijo que el papel podía haber sido plantado. La tercera vez dejó de hablar y miró su pata, que tenía una mancha de salsa.

Antes de cerrar el caso, Nilo pidió repetir toda la investigación desde el principio. Quería comprobar si una pista podía tener dos explicaciones. Las migas, por ejemplo, podían venir de una colación o de una bolsa abierta. La lata podía pertenecer a cualquier integrante del departamento. Y una huella de pata no señalaba automáticamente a un culpable, porque en esa casa todos tenían patas. Pipo celebró esa conclusión y pidió que quedara escrita en la pared. Miga dibujó cuatro huellas distintas para demostrarlo: una grande, una pequeña, una redonda y una que parecía una estrella. Nilo revisó cada dibujo con la lupa. Al final descubrió que la huella con forma de estrella era solo una mancha de lápiz. La borró con la pata, dejando una marca aún más grande. Pipo sugirió que la nueva marca también se agregara al expediente. Nilo estuvo de acuerdo, pero la clasificó como «desorden administrativo», una categoría que acababa de inventar para explicar los errores de su propia libreta.

La señora Elena apareció con una bandeja. En la bandeja no había vienesas, sino tostadas para todos. Explicó que la última vienesa se la había llevado al trabajo el lunes, porque la regla pedía dejar una nota y ella sí la había dejado. La nota estaba pegada en la puerta del refrigerador, detrás de un imán con forma de tomate. Nilo la encontró al mover el imán. Decía: «Me llevo la última para el almuerzo. Hay más mañana». El misterio de la vienesa estaba resuelto. La lata vacía era de un premio para gatos, y la mancha de salsa era de una tostada que Nilo había probado a escondidas.

El Comité Secreto se reunió una última vez para cerrar el caso. Nilo escribió que la vienesa no había sido robada: había sido trasladada con autorización y la nota estaba escondida detrás del tomate. Pipo pidió que la próxima investigación tuviera una pausa para dormir. Miga propuso que toda evidencia se revisara dos veces antes de acusar a alguien. Nilo aprobó ambas ideas y agregó una regla nueva: antes de abrir un caso, mirar detrás de los imanes. La señora Elena pegó la regla junto a la otra. Esa tarde apareció una nueva colación en el refrigerador con una etiqueta que decía «para el auditor». Nilo la observó desde lejos, tomó su libreta y escribió: «Caso número dos: quién dejó un regalo». Esta vez decidió esperar a leer la nota primero.
""".strip()

CAPTIONS = [
    "El martes desapareció la última vienesa.", "Nilo abrió el caso en su libreta.",
    "Pipo juró que solo fue por agua.", "La cobaya Miga encontró migas.",
    "La lupa no aclaró mucho.", "La investigación llegó bajo la mesa.",
    "Se formó el Comité Secreto de la Cocina.", "Nilo se nombró jefe de todo.",
    "La vigilancia comenzó a las once.", "El refrigerador hizo clic.",
    "Tres detectives saltaron al mismo tiempo.", "La cámara imaginaria encontró una silueta.",
    "Orejas triangulares. Cola larga. Sospechoso conocido.", "Nilo dijo que podía ser otro gato.",
    "Entonces apareció una lata vacía.", "La etiqueta decía: premio para después.",
    "Del collar cayó una nota doblada.", "La letra se parecía demasiado a la suya.",
    "La mancha de salsa tampoco ayudaba.", "Elena llegó con tostadas para todos.",
    "La nota estaba detrás del imán de tomate.", "La vienesa se había ido al trabajo.",
    "Caso cerrado: nadie la robó.", "Pipo pidió una pausa para dormir.",
    "Miga pidió revisar antes de acusar.", "Nilo agregó una regla nueva.",
    "Primero, mirar detrás de los imanes.", "El caso número dos podía esperar.",
]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(path, size=size)


def _draw_cat(draw: ImageDraw.ImageDraw, x: int, y: int, scale: int, mood: int) -> None:
    s = scale
    draw.ellipse((x + 15*s, y + 115*s, x + 180*s, y + 300*s), fill="#f0a54a", outline="#5b3525", width=5*s)
    draw.polygon([(x+25*s,y+155*s),(x+28*s,y+10*s),(x+100*s,y+95*s)], fill="#f0a54a", outline="#5b3525")
    draw.polygon([(x+105*s,y+95*s),(x+175*s,y+10*s),(x+170*s,y+155*s)], fill="#f0a54a", outline="#5b3525")
    draw.ellipse((x + 20*s, y + 60*s, x + 180*s, y + 220*s), fill="#f6bb68", outline="#5b3525", width=5*s)
    for ex in (x+65*s, x+135*s):
        draw.ellipse((ex-12*s, y+120*s, ex+12*s, y+152*s), fill="#85aa3e")
        draw.ellipse((ex-4*s, y+126*s, ex+4*s, y+148*s), fill="#202020")
    draw.polygon([(x+92*s,y+158*s),(x+110*s,y+158*s),(x+101*s,y+168*s)], fill="#b94f55")
    draw.arc((x+75*s,y+160*s,x+125*s,y+200*s), 5 if mood else 180, 175 if mood else 355, fill="#5b3525", width=4*s)
    for yy in (160, 175):
        draw.line((x+35*s,y+yy*s,x-10*s,y+(yy-5)*s), fill="#5b3525", width=3*s)
        draw.line((x+165*s,y+yy*s,x+210*s,y+(yy-5)*s), fill="#5b3525", width=3*s)
    draw.arc((x + 130*s, y + 185*s, x + 260*s, y + 360*s), 185, 350, fill="#d17d32", width=15*s)


def _make_card(index: int, caption: str, path: Path) -> None:
    w, h = 1280, 720
    img = Image.new("RGB", (w, h), "#17263f")
    top, bottom = (26, 51, 80), (12, 20, 36)
    d = ImageDraw.Draw(img)
    for yy in range(h):
        t = yy / h
        color = tuple(round(top[k] * (1-t) + bottom[k] * t) for k in range(3))
        d.line((0, yy, w, yy), fill=color)
    d.rectangle((0, 470, w, h), fill="#b78856")
    d.rectangle((0, 500, w, 520), fill="#e7c18a")
    d.rounded_rectangle((885, 130, 1150, 610), radius=24, fill="#d8e6f1", outline="#607d91", width=9)
    d.rectangle((911, 160, 1124, 575), fill="#f5f6e9")
    d.rounded_rectangle((1060, 330, 1090, 410), radius=12, fill="#687a88")
    d.ellipse((1095, 175, 1130, 210), fill="#ec6c46")
    d.rectangle((75, 46, 1205, 185), fill="#101a2d")
    d.rounded_rectangle((75, 46, 1205, 185), radius=27, outline="#ffc329", width=5)
    d.text((115, 66), "EL CASO DE LA VIENESA", font=_font(40, True), fill="#ffc329")
    d.text((115, 120), f"ACTA {index + 1:02d}  •  COMITÉ SECRETO DE LA COCINA", font=_font(24, True), fill="#d8e4f3")
    _draw_cat(d, 240 + (index % 4) * 28, 250, 1, index % 2)
    if index % 3 == 0:
        d.ellipse((630, 300, 760, 430), outline="#ffe062", width=15)
        d.line((740, 410, 820, 485), fill="#ffe062", width=18)
    elif index % 3 == 1:
        d.rounded_rectangle((625, 345, 790, 430), radius=32, fill="#d95451", outline="#792c35", width=6)
        d.ellipse((650, 355, 685, 420), fill="#f4d8b8")
        d.ellipse((730, 355, 765, 420), fill="#f4d8b8")
    else:
        d.rounded_rectangle((620, 320, 810, 455), radius=15, fill="#f7edc7", outline="#9f7d45", width=6)
        d.text((644, 355), "EVIDENCIA", font=_font(22, True), fill="#593c25")
    wrapped = wrap(caption, width=35)
    box_y = 558
    d.rounded_rectangle((115, box_y, 815, 685), radius=26, fill="#fff8e9", outline="#ffc329", width=5)
    line_y = box_y + 22
    for line in wrapped[:2]:
        d.text((150, line_y), line, font=_font(31, True), fill="#17263f")
        line_y += 43
    img.save(path, quality=92)


async def _tts(text: str, audio_path: Path, rate: str) -> None:
    import edge_tts
    await edge_tts.Communicate(text, VOICE, rate=rate).save(str(audio_path))


def _synthesize(text: str, audio_path: Path, rate: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_tts(text, audio_path, rate))
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, _tts(text, audio_path, rate)).result()


def _audio_duration(audio_path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        check=True, capture_output=True, text=True,
    )
    return float(probe.stdout.strip())


def create_pilot(work_dir: Path) -> tuple[Path, str, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    images = work_dir / "pilot_cards"
    images.mkdir(parents=True, exist_ok=True)
    audio = work_dir / "pilot_narration.mp3"
    rates = ["+0%", "-5%", "-10%", "-15%", "-20%", "-25%", "-30%"]
    rate_index = 2
    duration = 0.0
    for _ in range(5):
        _synthesize(STORY, audio, rates[rate_index])
        duration = _audio_duration(audio)
        if 540 <= duration <= 690:
            break
        rate_index = min(len(rates) - 1, rate_index + 1) if duration < 540 else max(0, rate_index - 1)
    if not 510 <= duration <= 720:
        raise RuntimeError(f"La narración original dura {duration:.1f}s; debe quedar entre 510 y 720s.")

    for i, caption in enumerate(CAPTIONS):
        _make_card(i, caption, images / f"scene_{i:02d}.jpg")
    scene_seconds = duration / len(CAPTIONS)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for i in range(len(CAPTIONS)):
        cmd += ["-loop", "1", "-framerate", "24", "-t", f"{scene_seconds:.4f}", "-i", str(images / f"scene_{i:02d}.jpg")]
    cmd += ["-i", str(audio)]
    filters = []
    labels = []
    for i in range(len(CAPTIONS)):
        label = f"v{i}"
        filters.append(f"[{i}:v]zoompan=z='min(zoom+0.00008,1.03)':d=1:s=1280x720:fps=24,setpts=PTS-STARTPTS[{label}]")
        labels.append(f"[{label}]")
    filters.append(f"{''.join(labels)}concat=n={len(CAPTIONS)}:v=1:a=0[vout]")
    output = work_dir / "pilot_original.mp4"
    cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]", "-map", f"{len(CAPTIONS)}:a:0", "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", "24", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(output)]
    subprocess.run(cmd, check=True)
    return output, TITLE, HOOK
