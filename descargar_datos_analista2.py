"""Descarga oficial sin regenerar config.json, informes ni particiones.

La extracción no entrena ni evalúa imágenes. El entrenador solo abre los CSV
train y val. Se reutilizan la URL y la verificación SHA-256 del coordinador.
"""

from preparar_trashnet import download_and_extract


if __name__ == "__main__":
    download_and_extract()
    print("Descarga verificada y extraída. Configuración y particiones intactas.")
