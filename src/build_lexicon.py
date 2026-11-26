"""Build the offense lexicon from the Revised Penal Code, Book Two.

Run from the project root:
    .venv/Scripts/python src/build_lexicon.py

Reads data/external/rpc_wipo.html, the Revised Penal Code (Act No. 3815) as
published on WIPO Lex (https://www.wipo.int/wipolex/en/legislation/details/3465).
The link labeled PDF on that page returns this HTML page, which holds the
full text of the Act.

Writes:
  data/lexicon/lexicon.csv            alias, label, category, source, ngram_len
  data/lexicon/book_two_articles.csv  every Book Two article title, and whether
                                      and how it went into the lexicon

How the lexicon is made:
  1. Every Book Two article heading ("Art. 248. Murder. —") is read with a
     regular expression, together with the Title it falls under, which
     becomes its category ("crimes against persons").
  2. The title is cleaned into a lowercase alias: "Who are guilty of robbery"
     becomes "robbery", and "Swindling (estafa)" becomes "swindling" and
     "estafa".
  3. RPC_OFFENSES lists the articles that define an offense, the label each
     one maps to, and the extra names courts use for it, such as "robbery
     with homicide". Articles that only set penalties, give definitions, or
     were repealed are left out; book_two_articles.csv says why.
  4. Offenses from special penal laws that are common in Supreme Court
     decisions, such as the sale of dangerous drugs, are added with the
     category "special penal laws".
"""
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RPC_SOURCE_PATH = ROOT / "data" / "external" / "rpc_wipo.html"
OUT_DIR = ROOT / "data" / "lexicon"

COLUMNS = ["alias", "label", "category", "source", "ngram_len"]
SPECIAL_LAWS_CATEGORY = "special penal laws"
# Aliases made from article titles longer than this are dropped, because
# courts shorten them. Longer names that courts do write in full, such as
# "reckless imprudence resulting in homicide", are listed by hand.
MAX_TITLE_ALIAS_WORDS = 6

ARTICLE_HEADING = re.compile(r"^(\[?)(?:Art\.|Article)\s*(\d+(?:-[A-Z])?)\.\s*(.+?)\s*\.?\s*—")
TITLE_HEADING = re.compile(r"^Title\s+[A-Z][a-z]+$")

# The WIPO text numbers Article 294 as a second Article 295.
NUMBER_FIXES = {("295", "Robbery with violence against or intimidation of persons; Penalties"): "294"}

# Republic Act No. 8353 (1997) moved rape from Article 335, under crimes
# against chastity, to Article 266-A, under crimes against persons. The WIPO
# text is the older version.
MOVED_ARTICLES = {
    "335": {
        "category": "crimes against persons",
        "source": "RPC Art. 266-A (RA 8353; formerly Art. 335)",
    }
}

# Article -> (label, extra aliases). An extra alias is a string, or an
# (alias, label) pair when it names a different offense than the article's
# main label, such as the special complex crime "robbery with homicide".
RPC_OFFENSES = {
    # Title One: crimes against national security and the law of nations
    "114": ("TREASON", []),
    "115": ("CONSPIRACY_TO_COMMIT_TREASON", ["conspiracy to commit treason", "proposal to commit treason"]),
    "116": ("MISPRISION_OF_TREASON", []),
    "117": ("ESPIONAGE", []),
    "118": ("INCITING_TO_WAR", ["inciting to war"]),
    "119": ("VIOLATION_OF_NEUTRALITY", []),
    "120": ("CORRESPONDENCE_WITH_HOSTILE_COUNTRY", []),
    "121": ("FLIGHT_TO_ENEMY_COUNTRY", []),
    "122": ("PIRACY", ["piracy", ("mutiny", "MUTINY"), ("mutiny on the high seas", "MUTINY")]),
    "123": ("QUALIFIED_PIRACY", []),
    # Title Two: crimes against the fundamental laws of the State
    "124": ("ARBITRARY_DETENTION", []),
    "126": ("DELAYING_RELEASE", []),
    "128": ("VIOLATION_OF_DOMICILE", []),
    "129": ("SEARCH_WARRANTS_MALICIOUSLY_OBTAINED", ["search warrants maliciously obtained"]),
    "130": ("SEARCHING_DOMICILE_WITHOUT_WITNESSES", []),
    "131": ("PROHIBITION_OF_PEACEFUL_MEETINGS", ["dissolution of peaceful meetings", "interruption of peaceful meetings"]),
    "132": ("INTERRUPTION_OF_RELIGIOUS_WORSHIP", []),
    "133": ("OFFENDING_RELIGIOUS_FEELINGS", ["offending religious feelings"]),
    # Title Three: crimes against public order
    "134": ("REBELLION", ["rebellion", "insurrection"]),
    "134-A": ("COUP_DETAT", []),
    "136": (
        "CONSPIRACY_TO_COMMIT_REBELLION",
        ["conspiracy to commit rebellion", "proposal to commit rebellion", "conspiracy to commit coup d'etat"],
    ),
    "137": ("DISLOYALTY_OF_PUBLIC_OFFICERS", ["disloyalty of public officers"]),
    "138": ("INCITING_TO_REBELLION", ["inciting to rebellion", "inciting a rebellion"]),
    "139": ("SEDITION", []),
    "141": ("CONSPIRACY_TO_COMMIT_SEDITION", []),
    "142": ("INCITING_TO_SEDITION", []),
    "144": ("DISTURBANCE_OF_PROCEEDINGS", []),
    "145": ("VIOLATION_OF_PARLIAMENTARY_IMMUNITY", []),
    "146": ("ILLEGAL_ASSEMBLY", ["illegal assembly"]),
    "147": ("ILLEGAL_ASSOCIATION", ["illegal association"]),
    "148": ("DIRECT_ASSAULT", ["direct assault"]),
    "149": ("INDIRECT_ASSAULT", ["indirect assault"]),
    "151": (
        "RESISTANCE_AND_DISOBEDIENCE",
        ["resistance and disobedience", "disobedience to a person in authority"],
    ),
    "153": ("TUMULTUOUS_DISTURBANCE", ["tumultuous disturbance"]),
    "154": ("UNLAWFUL_UTTERANCES", ["unlawful utterances"]),
    "155": ("ALARMS_AND_SCANDALS", []),
    "156": ("DELIVERY_OF_PRISONERS_FROM_JAIL", ["delivery of prisoners from jail"]),
    "157": ("EVASION_OF_SERVICE_OF_SENTENCE", []),
    "159": ("VIOLATION_OF_CONDITIONAL_PARDON", ["violation of conditional pardon"]),
    # Title Four: crimes against public interest
    "162": ("FORGERY", ["using forged signature"]),
    "163": ("COUNTERFEITING", ["false coins", "counterfeit coins"]),
    "164": ("COUNTERFEITING", []),
    "166": ("COUNTERFEITING", ["counterfeiting", "forging treasury notes", "forging bank notes", "counterfeit bank notes"]),
    "168": ("COUNTERFEITING", ["false bank notes", "false treasury notes"]),
    "169": ("FORGERY", []),
    "170": ("FALSIFICATION", []),
    "171": (
        "FALSIFICATION",
        [
            "falsification",
            "falsification of public documents",
            "falsification of public document",
            "falsification of official documents",
            "falsification of official document",
        ],
    ),
    "172": (
        "FALSIFICATION",
        [
            "falsification of private documents",
            "falsification of private document",
            "falsification of commercial documents",
            "falsification of commercial document",
            "falsification by private individual",
            "use of falsified documents",
            "use of falsified document",
        ],
    ),
    "174": ("FALSE_CERTIFICATES", ["false medical certificate", "false medical certificates"]),
    "175": ("FALSE_CERTIFICATES", []),
    "177": ("USURPATION_OF_AUTHORITY", ["usurpation of authority", "usurpation of official functions"]),
    "178": ("USING_FICTITIOUS_NAME", ["using fictitious name", "use of fictitious name"]),
    "179": ("ILLEGAL_USE_OF_UNIFORMS", ["illegal use of uniforms"]),
    "180": ("FALSE_TESTIMONY", ["false testimony"]),
    "181": ("FALSE_TESTIMONY", []),
    "182": ("FALSE_TESTIMONY", []),
    "183": ("PERJURY", ["perjury"]),
    "184": ("FALSE_TESTIMONY", []),
    "185": ("MACHINATIONS_IN_PUBLIC_AUCTIONS", []),
    # Title Six: crimes against public morals
    "200": ("GRAVE_SCANDAL", []),
    "201": ("OBSCENITY", ["obscene publications", "indecent shows", "immoral doctrines"]),
    "202": ("PROSTITUTION", ["prostitution"]),
    # Title Seven: crimes committed by public officers
    "204": ("UNJUST_JUDGMENT", ["unjust judgment"]),
    "205": ("UNJUST_JUDGMENT", []),
    "206": ("UNJUST_INTERLOCUTORY_ORDER", []),
    "207": ("MALICIOUS_DELAY", ["malicious delay in the administration of justice"]),
    "208": ("DERELICTION_OF_DUTY", ["dereliction of duty", "negligence and tolerance"]),
    "209": ("BETRAYAL_OF_TRUST_BY_ATTORNEY", ["betrayal of trust by an attorney"]),
    "210": ("BRIBERY", ["bribery"]),
    "211": ("BRIBERY", []),
    "212": ("CORRUPTION_OF_PUBLIC_OFFICIALS", []),
    "213": (
        "FRAUD_AGAINST_PUBLIC_TREASURY",
        [
            "frauds against the public treasury",
            "fraud against the public treasury",
            ("illegal exactions", "ILLEGAL_EXACTIONS"),
        ],
    ),
    "215": ("PROHIBITED_TRANSACTIONS", []),
    "216": ("PROHIBITED_INTEREST", ["possession of prohibited interest"]),
    "217": ("MALVERSATION", ["malversation", "malversation of public funds"]),
    "218": ("FAILURE_TO_RENDER_ACCOUNTS", ["failure to render accounts"]),
    "220": ("TECHNICAL_MALVERSATION", ["technical malversation", "illegal use of public funds"]),
    "223": (
        "INFIDELITY_IN_CUSTODY_OF_PRISONERS",
        ["infidelity in the custody of prisoners", "infidelity in the custody of prisoner"],
    ),
    "224": ("INFIDELITY_IN_CUSTODY_OF_PRISONERS", []),
    "225": ("INFIDELITY_IN_CUSTODY_OF_PRISONERS", ["escape of prisoner"]),
    "226": (
        "INFIDELITY_IN_CUSTODY_OF_DOCUMENTS",
        ["infidelity in the custody of documents", "infidelity in the custody of document"],
    ),
    "227": ("INFIDELITY_IN_CUSTODY_OF_DOCUMENTS", []),
    "228": ("INFIDELITY_IN_CUSTODY_OF_DOCUMENTS", []),
    "229": ("REVELATION_OF_SECRETS", ["revelation of secrets"]),
    "231": ("OPEN_DISOBEDIENCE", []),
    "233": ("REFUSAL_OF_ASSISTANCE", []),
    "234": ("REFUSAL_TO_DISCHARGE_ELECTIVE_OFFICE", []),
    "235": ("MALTREATMENT_OF_PRISONERS", []),
    "238": ("ABANDONMENT_OF_OFFICE", ["abandonment of office"]),
    "239": ("USURPATION_OF_POWERS", []),
    "240": ("USURPATION_OF_POWERS", []),
    "241": ("USURPATION_OF_POWERS", []),
    "244": ("UNLAWFUL_APPOINTMENTS", ["unlawful appointment"]),
    "245": ("ABUSES_AGAINST_CHASTITY", []),
    # Title Eight: crimes against persons
    "246": ("PARRICIDE", []),
    "248": ("MURDER", ["murdered"]),
    "249": ("HOMICIDE", []),
    "251": ("TUMULTUOUS_AFFRAY", ["tumultuous affray"]),
    "253": ("ASSISTANCE_TO_SUICIDE", ["assistance to suicide"]),
    "254": (
        "DISCHARGE_OF_FIREARMS",
        ["discharge of firearm", "illegal discharge of firearm", "illegal discharge of firearms"],
    ),
    "255": ("INFANTICIDE", []),
    "256": ("ABORTION", ["abortion"]),
    "257": ("ABORTION", []),
    "260": ("DUEL", ["duel"]),
    "261": ("DUEL", []),
    "262": ("MUTILATION", []),
    "263": ("SERIOUS_PHYSICAL_INJURIES", []),
    "264": ("ADMINISTERING_INJURIOUS_SUBSTANCES", ["administering injurious substances"]),
    "265": ("LESS_SERIOUS_PHYSICAL_INJURIES", []),
    "266": ("SLIGHT_PHYSICAL_INJURIES", ["slight physical injuries"]),
    # Title Nine: crimes against personal liberty and security
    "267": (
        "KIDNAPPING",
        [
            "kidnapping",
            "kidnapped",
            "serious illegal detention",
            "kidnapping for ransom",
            ("kidnapping with homicide", "KIDNAPPING_WITH_HOMICIDE"),
        ],
    ),
    "268": ("SLIGHT_ILLEGAL_DETENTION", []),
    "269": ("UNLAWFUL_ARREST", []),
    "270": (
        "FAILURE_TO_RETURN_A_MINOR",
        ["kidnapping and failure to return a minor", "failure to return a minor"],
    ),
    "271": ("INDUCING_A_MINOR_TO_ABANDON_HOME", ["inducing a minor to abandon his home"]),
    "272": ("SLAVERY", []),
    "273": ("EXPLOITATION_OF_CHILD_LABOR", []),
    "274": ("INVOLUNTARY_SERVITUDE", ["involuntary servitude", "services rendered under compulsion"]),
    "275": (
        "ABANDONMENT_OF_PERSONS_IN_DANGER",
        ["abandonment of person in danger", "abandonment of persons in danger"],
    ),
    "276": ("ABANDONMENT_OF_MINOR", []),
    "277": ("ABANDONMENT_OF_MINOR", ["abandonment of minor", "abandonment of a minor"]),
    "278": ("EXPLOITATION_OF_MINORS", []),
    "280": ("TRESPASS_TO_DWELLING", ["trespass to dwelling"]),
    "281": ("TRESPASS_TO_PROPERTY", ["trespass to property", "trespass"]),
    "282": ("GRAVE_THREATS", ["grave threat"]),
    "283": ("LIGHT_THREATS", []),
    "285": ("LIGHT_THREATS", []),
    "286": ("GRAVE_COERCION", ["grave coercion"]),
    "287": ("LIGHT_COERCION", ["light coercion", ("unjust vexation", "UNJUST_VEXATION")]),
    "290": ("DISCOVERING_SECRETS", []),
    "292": ("REVELATION_OF_INDUSTRIAL_SECRETS", []),
    # Title Ten: crimes against property
    "293": ("ROBBERY", ["robbed"]),
    "294": (
        "ROBBERY",
        [
            "robbery with violence against or intimidation of persons",
            "robbery with violence",
            "robbery with intimidation",
            ("robbery with homicide", "ROBBERY_WITH_HOMICIDE"),
            ("robbery with rape", "ROBBERY_WITH_RAPE"),
            ("robbery with physical injuries", "ROBBERY_WITH_PHYSICAL_INJURIES"),
            ("robbery with serious physical injuries", "ROBBERY_WITH_PHYSICAL_INJURIES"),
        ],
    ),
    "299": ("ROBBERY", ["robbery in an inhabited house"]),
    "300": ("ROBBERY", ["robbery in band", "robbery by a band"]),
    "304": ("POSSESSION_OF_PICKLOCKS", ["possession of picklocks"]),
    "306": ("BRIGANDAGE", ["brigandage"]),
    "308": ("THEFT", []),
    "310": ("QUALIFIED_THEFT", []),
    "312": ("USURPATION_OF_REAL_PROPERTY", ["usurpation of real property", "usurpation of real rights"]),
    "313": ("ALTERING_BOUNDARIES", ["altering boundaries"]),
    "314": ("FRAUDULENT_INSOLVENCY", []),
    "315": ("ESTAFA", []),
    "318": ("OTHER_DECEITS", []),
    "319": (
        "REMOVAL_OF_MORTGAGED_PROPERTY",
        ["removal of mortgaged property", "sale of mortgaged property", "pledge of mortgaged property"],
    ),
    "320": ("ARSON", ["arson", "simple arson"]),
    "327": ("MALICIOUS_MISCHIEF", []),
    "328": ("MALICIOUS_MISCHIEF", []),
    # Title Eleven: crimes against chastity
    "333": ("ADULTERY", []),
    "334": ("CONCUBINAGE", []),
    "335": (
        "RAPE",
        ["raped", "statutory rape", "qualified rape", "rape by sexual assault", "rape through sexual assault"],
    ),
    "336": ("ACTS_OF_LASCIVIOUSNESS", []),
    "337": ("SEDUCTION", ["seduction"]),
    "338": ("SEDUCTION", []),
    "340": ("CORRUPTION_OF_MINORS", []),
    "341": ("WHITE_SLAVE_TRADE", []),
    "342": ("FORCIBLE_ABDUCTION", []),
    "343": ("CONSENTED_ABDUCTION", []),
    # Title Twelve: crimes against the civil status of persons
    "347": ("SIMULATION_OF_BIRTH", ["simulation of birth", "simulation of births"]),
    "348": ("USURPATION_OF_CIVIL_STATUS", []),
    "349": ("BIGAMY", []),
    "350": ("ILLEGAL_MARRIAGE", ["illegal marriage"]),
    "351": ("PREMATURE_MARRIAGE", ["premature marriage"]),
    "352": ("ILLEGAL_MARRIAGE_CEREMONY", []),
    # Title Thirteen: crimes against honor
    "353": ("LIBEL", []),
    "356": ("THREATENING_TO_PUBLISH", ["threatening to publish"]),
    "358": ("SLANDER", ["oral defamation", "grave oral defamation", "slight oral defamation"]),
    "359": ("SLANDER_BY_DEED", []),
    "363": ("INCRIMINATING_INNOCENT_PERSON", []),
    "364": ("INTRIGUING_AGAINST_HONOR", []),
    # Title Fourteen: quasi-offenses
    "365": (
        "RECKLESS_IMPRUDENCE",
        [
            "reckless imprudence",
            "simple imprudence",
            # Listed in full so "homicide" inside them is not read as a
            # separate killing.
            "reckless imprudence resulting in homicide",
            "reckless imprudence resulting in multiple homicide",
            "reckless imprudence resulting in serious physical injuries",
            "reckless imprudence resulting in damage to property",
        ],
    ),
}

# Article titles that would make a misleading alias, so only the extra
# aliases above are used for these articles.
TITLE_NOT_USED = {
    "202",  # "vagrants and prostitutes": vagrancy was decriminalized by RA 10158 (2012)
    "208",  # "prosecution of offenses" also names a normal court process
    "260",  # "responsibility of participants in a duel"
    "281",  # "other forms of trespass"
    "306",  # "brigands": courts name the crime "brigandage"
    "365",  # "imprudence and negligence" is too general to mark an offense
}

# Offenses defined outside the Revised Penal Code that are common in criminal
# decisions of the Supreme Court: (alias, label, source).
SPECIAL_LAWS = [
    ("illegal sale of dangerous drugs", "ILLEGAL_SALE_OF_DRUGS", "RA 9165"),
    ("illegal sale of shabu", "ILLEGAL_SALE_OF_DRUGS", "RA 9165"),
    ("illegal sale of marijuana", "ILLEGAL_SALE_OF_DRUGS", "RA 9165"),
    ("sale of dangerous drugs", "ILLEGAL_SALE_OF_DRUGS", "RA 9165"),
    ("illegal possession of dangerous drugs", "ILLEGAL_POSSESSION_OF_DRUGS", "RA 9165"),
    ("illegal possession of shabu", "ILLEGAL_POSSESSION_OF_DRUGS", "RA 9165"),
    ("illegal possession of marijuana", "ILLEGAL_POSSESSION_OF_DRUGS", "RA 9165"),
    ("possession of dangerous drugs", "ILLEGAL_POSSESSION_OF_DRUGS", "RA 9165"),
    ("illegal possession of drug paraphernalia", "ILLEGAL_POSSESSION_OF_DRUG_PARAPHERNALIA", "RA 9165"),
    ("possession of drug paraphernalia", "ILLEGAL_POSSESSION_OF_DRUG_PARAPHERNALIA", "RA 9165"),
    ("illegal possession of firearm", "ILLEGAL_POSSESSION_OF_FIREARMS", "RA 10591"),
    ("illegal possession of firearms", "ILLEGAL_POSSESSION_OF_FIREARMS", "RA 10591"),
    ("illegal possession of firearm and ammunition", "ILLEGAL_POSSESSION_OF_FIREARMS", "RA 10591"),
    ("illegal possession of firearms and ammunition", "ILLEGAL_POSSESSION_OF_FIREARMS", "RA 10591"),
    ("illegal possession of explosive", "ILLEGAL_POSSESSION_OF_EXPLOSIVES", "PD 1866"),
    ("illegal possession of explosives", "ILLEGAL_POSSESSION_OF_EXPLOSIVES", "PD 1866"),
    ("child abuse", "CHILD_ABUSE", "RA 7610"),
    ("lascivious conduct", "LASCIVIOUS_CONDUCT", "RA 7610"),
    ("violence against women", "VIOLENCE_AGAINST_WOMEN", "RA 9262"),
    ("violence against women and their children", "VIOLENCE_AGAINST_WOMEN", "RA 9262"),
    ("trafficking in persons", "TRAFFICKING_IN_PERSONS", "RA 9208"),
    ("qualified trafficking in persons", "TRAFFICKING_IN_PERSONS", "RA 9208"),
    ("qualified trafficking", "TRAFFICKING_IN_PERSONS", "RA 9208"),
    ("illegal recruitment", "ILLEGAL_RECRUITMENT", "RA 8042"),
    ("illegal recruitment in large scale", "ILLEGAL_RECRUITMENT", "RA 8042"),
    ("large scale illegal recruitment", "ILLEGAL_RECRUITMENT", "RA 8042"),
    ("carnapping", "CARNAPPING", "RA 10883"),
    ("qualified carnapping", "CARNAPPING", "RA 10883"),
    ("bouncing checks", "BOUNCING_CHECKS", "BP 22"),
    ("bouncing check", "BOUNCING_CHECKS", "BP 22"),
    ("fencing", "FENCING", "PD 1612"),
    ("highway robbery", "HIGHWAY_ROBBERY", "PD 532"),
    ("highway robbery with homicide", "HIGHWAY_ROBBERY", "PD 532"),
    ("cyber libel", "CYBER_LIBEL", "RA 10175"),
    ("child pornography", "CHILD_PORNOGRAPHY", "RA 9775"),
    ("illegal gambling", "ILLEGAL_GAMBLING", "PD 1602"),
]

