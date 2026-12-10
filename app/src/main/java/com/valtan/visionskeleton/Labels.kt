package com.valtan.visionskeleton

/** COCO class names, in Italian, in model order. */
val COCO_LABELS = arrayOf(
    "persona", "bicicletta", "auto", "moto", "aereo", "autobus", "treno", "camion", "barca",
    "semaforo", "idrante", "stop", "parchimetro", "panchina", "uccello", "gatto", "cane",
    "cavallo", "pecora", "mucca", "elefante", "orso", "zebra", "giraffa", "zaino", "ombrello",
    "borsa", "cravatta", "valigia", "frisbee", "sci", "snowboard", "palla", "aquilone",
    "mazza da baseball", "guanto da baseball", "skateboard", "surf", "racchetta", "bottiglia",
    "bicchiere da vino", "tazza", "forchetta", "coltello", "cucchiaio", "ciotola", "banana",
    "mela", "panino", "arancia", "broccoli", "carota", "hot dog", "pizza", "ciambella", "torta",
    "sedia", "divano", "pianta", "letto", "tavolo", "WC", "TV", "portatile", "mouse",
    "telecomando", "tastiera", "cellulare", "microonde", "forno", "tostapane", "lavandino",
    "frigorifero", "libro", "orologio", "vaso", "forbici", "orsacchiotto", "phon", "spazzolino",
)

fun labelFor(id: Int) = COCO_LABELS.getOrElse(id) { "classe $id" }
