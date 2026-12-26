"""Curated vocabularies: brand / model terms to mask, and product aspects."""

BRANDS = ("omega", "cartier")

# Words that identify the brand or a specific product rather than how owners
# talk. They are removed before any "theme" analysis so that results describe
# language, not catalogue names.
PRODUCT_TERMS = {
    "omega": [
        "omega", "omegas", "seamaster", "seamasters", "speedmaster", "speedmasters",
        "speedy", "speedies", "moonwatch", "moonswatch", "planet", "ocean", "aqua",
        "terra", "constellation", "connie", "railmaster", "globemaster", "ville",
        "deville", "ploprof", "smp", "smpc", "po", "at", "sm300", "nttd", "bond",
        "skyfall", "spectre", "snoopy", "apollo", "hesalite", "coaxial", "co-axial",
        "axial", "metas", "swatch", "dark", "side", "moon", "ultraman", "flightmaster",
        "dynamic", "geneve", "worldtimer", "aquaterra", "zealande", "liquidmetal",
        "sedna", "moonshine", "diver", "divers", "professional", "pro",
    ],
    "cartier": [
        "cartier", "cartiers", "tank", "tanks", "santos", "dumont", "ballon", "bleu",
        "pasha", "panthere", "panthère", "roadster", "ronde", "solo", "must",
        "francaise", "française", "americaine", "américaine", "anglaise", "louis",
        "lc", "calibre", "drive", "cle", "clé", "basculante", "galbee", "galbée",
        "carree", "carrée", "solarbeat", "croisiere", "vermeil", "baignoire",
        "crash", "tortue", "rotonde", "cintree", "cintrée", "normale", "chinoise",
        "divan", "xl", "mc", "de", "la", "le", "du", "vendome", "tonneau", "pebble",
        "mini", "jumbo", "asymetrique",
    ],
}
MASK_TERMS = frozenset(t for terms in PRODUCT_TERMS.values() for t in terms)

# Model families tracked in the "what gets discussed" table (regex per family).
MODEL_FAMILIES = {
    "omega": {
        "Speedmaster": r"speedmaster|speedy|moonwatch",
        "Seamaster 300 / Diver": r"seamaster|smpc?\b|300m|sm300",
        "Aqua Terra": r"aqua ?terra|\bat\b(?=.{0,20}(?:blue|dial|38|41))",
        "Planet Ocean": r"planet ocean|\bpo\b",
        "Constellation": r"constellation|\bconnie\b|globemaster",
        "De Ville": r"de ?ville",
        "Railmaster": r"railmaster",
        "MoonSwatch": r"moonswatch",
    },
    "cartier": {
        "Tank": r"\btanks?\b",
        "Santos": r"santos",
        "Ballon Bleu": r"ballon",
        "Pasha": r"pasha",
        "Panthère": r"panth[eè]re",
        "Roadster": r"roadster",
        "Ronde": r"\bronde\b",
        "Drive / Calibre": r"drive de|calibre de|\bcalibre\b",
    },
}

# Product aspects for sentence-level sentiment. Keys are display names, values
# are regexes matched against lower-cased sentences.
ASPECTS = {
    "Bracelet & strap": r"\b(bracelets?|straps?|clasps?|links?|nato|rubber|leather|buckle|micro-?adjust\w*)\b",
    "Dial & look": r"\b(dials?|hands|indices|numerals?|lume|colou?rs?|finish\w*|polish\w*|design|looks?|aesthetic\w*)\b",
    "Movement & accuracy": r"\b(movements?|cal(?:iber|ibre)s?|accura\w+|quartz|automatic|mechanical|power reserve|chronometer|magnet\w*|spd|seconds? (?:per|a) day)\b",
    "Size & fit": r"\b(\d{2}(?:\.\d)? ?mm|size[ds]?|sizing|wrists?|thick\w*|lug to lug|lugs?|wears?|fits?|small|large|big)\b",
    "Service & repair": r"\b(servic\w+|repairs?|warranty|overhaul\w*|watchmakers?|boutiques?|customer service|ad|ads|dealers?)\b",
    "Price & value": r"\b(prices?|priced|pricing|value|expensive|cheap\w*|afford\w*|discounts?|msrp|retail|resale|worth|cost[s]?|\$ ?\d+|deal)\b",
    "Authenticity": r"\b(fakes?|authentic\w*|genuine|replicas?|counterfeit\w*|legit\w*|franken\w*|redial\w*)\b",
    "Heritage & status": r"\b(heritage|histor\w+|iconic|icon|classic|vintage|legacy|prestig\w+|luxur\w+|status|brand|jewel\w+)\b",
}

STOPWORDS_EXTRA = frozenset(
    "watch watches just like would one get got really also even much still im ive dont "
    "thats cant didnt doesnt youre theyre thing things lot bit know think going see said "
    "could way well good great nice new time back want make made sure say go many "
    "people someone something anyone thanks thank yes no ok etc may might us http https "
    "www com tapatalk iphone attachment view emoji th st nd rd "
    "dont doesnt didnt im ive id ill thats isnt wasnt cant wont youre theyre hes shes "
    "theres whats wouldnt couldnt shouldnt havent hasnt arent werent youll youve lets its "
    "does did right look looks looking makes say says got getting come came use used "
    "need actually probably pretty quite little maybe definitely want wanted".split()
)
