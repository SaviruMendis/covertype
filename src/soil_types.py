"""
Soil Type legend for the UCI Covertype dataset (USFS Ecological Landtype Unit codes).

Source: UCI Machine Learning Repository, Covertype dataset documentation
(https://archive.ics.uci.edu/dataset/31/covertype). Reproduced here only as short,
factual category labels (a data dictionary), not as creative or narrative text.
"""

SOIL_TYPE_LABELS = {
    1:  "1 - Cathedral family, rock outcrop complex, extremely stony",
    2:  "2 - Vanet-Ratake families complex, very stony",
    3:  "3 - Haploborolis, rock outcrop complex, rubbly",
    4:  "4 - Ratake family, rock outcrop complex, rubbly",
    5:  "5 - Vanet family, rock outcrop complex, rubbly",
    6:  "6 - Vanet-Wetmore families, rock outcrop complex, stony",
    7:  "7 - Gothic family",
    8:  "8 - Supervisor-Limber families complex",
    9:  "9 - Troutville family, very stony",
    10: "10 - Bullwark-Catamount families, rock outcrop complex, rubbly",
    11: "11 - Bullwark-Catamount families, rock land complex, rubbly",
    12: "12 - Legault family, rock land complex, stony",
    13: "13 - Catamount family, rock land, Bullwark family complex, rubbly",
    14: "14 - Pachic Argiborolis, Aquolis complex",
    15: "15 - Unspecified in the USFS soil and ELU survey",
    16: "16 - Cryaquolis, Cryoborolis complex",
    17: "17 - Gateview family, Cryaquolis complex",
    18: "18 - Rogert family, very stony",
    19: "19 - Typic Cryaquolis, Borohemists complex",
    20: "20 - Typic Cryaquepts, Typic Cryaquolls complex",
    21: "21 - Typic Cryaquolls, Leighcan family, till substratum complex",
    22: "22 - Leighcan family, till substratum, extremely bouldery",
    23: "23 - Leighcan family, till substratum, Typic Cryaquolls complex",
    24: "24 - Leighcan family, extremely stony",
    25: "25 - Leighcan family, warm, extremely stony",
    26: "26 - Granile-Catamount families complex, very stony",
    27: "27 - Leighcan family, warm, rock outcrop complex, extremely stony",
    28: "28 - Leighcan family, rock outcrop complex, extremely stony",
    29: "29 - Como-Legault families complex, extremely stony",
    30: "30 - Como family, rock land, Legault family complex, extremely stony",
    31: "31 - Leighcan-Catamount families complex, extremely stony",
    32: "32 - Catamount family, rock outcrop, Leighcan family complex, extremely stony",
    33: "33 - Leighcan-Catamount families, rock outcrop complex, extremely stony",
    34: "34 - Cryorthents, rock land complex, extremely stony",
    35: "35 - Cryumbrepts, rock outcrop, Cryaquepts complex",
    36: "36 - Bross family, rock land, Cryumbrepts complex, extremely stony",
    37: "37 - Rock outcrop, Cryumbrepts, Cryorthents complex, extremely stony",
    38: "38 - Leighcan-Moran families, Cryaquolls complex, extremely stony",
    39: "39 - Moran family, Cryorthents, Leighcan family complex, extremely stony",
    40: "40 - Moran family, Cryorthents, rock land complex, extremely stony",
}

WILDERNESS_AREA_LABELS = {
    1: "1 - Rawah Wilderness Area",
    2: "2 - Neota Wilderness Area",
    3: "3 - Comanche Peak Wilderness Area",
    4: "4 - Cache la Poudre Wilderness Area",
}

COVER_TYPE_LABELS = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

# One earthy accent per cover type, drawn from the app's palette family
COVER_TYPE_COLORS = {
    1: "#1B4332",  # Spruce/Fir        - deep forest green
    2: "#40916C",  # Lodgepole Pine    - mid pine green
    3: "#74A57F",  # Ponderosa Pine    - sage green
    4: "#BC6C25",  # Cottonwood/Willow - riverbank amber
    5: "#DDA15E",  # Aspen             - golden aspen
    6: "#588157",  # Douglas-fir       - muted spruce
    7: "#3A5A40",  # Krummholz         - alpine dark green
}

COVER_TYPE_ICONS = {
    1: "\U0001F332",  # evergreen tree
    2: "\U0001F332",
    3: "\U0001F332",
    4: "\U0001F333",  # deciduous tree
    5: "\U0001F342",  # fallen leaf
    6: "\U0001F332",
    7: "\U0001F3D4",  # snow-capped mountain
}
