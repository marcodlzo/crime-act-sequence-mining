"""Build the lexicon of criminal acts narrated in the facts of a decision.

Run from the project root:
    .venv/Scripts/python src/build_act_lexicon.py

Writes data/lexicon/acts.csv with the same columns as the offense lexicon
(alias, label, category, source, ngram_len), so the same OffenseMatcher reads it.

Why acts as well as offenses: courts name offenses in writing order (the
charge first, then the legal discussion), but they narrate what happened in
time order: "they had a drinking session ... an argument ensued ... the
accused stabbed the victim ... and fled". Sequences of acts therefore follow
the order of events.

The aliases were chosen by reading the narrative sentences of about 130
decisions. Precision matters more than recall: a wrong act in a sequence
misleads the pattern mining, while a missed one only shortens it. So common
verbs that also have everyday or legal meanings are only listed with the
words around them ("took her bag", not "took", which also appears in "took
place" and "took the witness stand"; "an argument ensued", not "argued",
which usually means a legal argument).

The offense lexicon is matched separately, so an alias here may also be an
offense alias ("raped").
"""
from pathlib import Path

import pandas as pd

from extract_offenses import tokenize

ROOT = Path(__file__).resolve().parents[1]
ACTS_PATH = ROOT / "data" / "lexicon" / "acts.csv"
SOURCE = "hand-curated from SC decisions"
IGNORED_CATEGORY = "not an act"
COLUMNS = ["alias", "label", "category", "source", "ngram_len"]

PRONOUNS = ["him", "her", "them", "the victim"]
POSSESSIVES = ["his", "her", "their", "the"]


def combine(verbs, middles, objects=("",)):
    """Every "verb middle object" phrase, such as "took her bag"."""
    return [" ".join(part for part in (verb, middle, obj) if part) for verb in verbs for middle in middles for obj in objects]


PROPERTY_OBJECTS = [
    "bag", "wallet", "cellphone", "cell phone", "mobile phone", "money", "cash", "necklace", "jewelry",
    "bracelet", "ring", "watch", "purse", "motorcycle", "belongings", "valuables", "earrings",
]
DWELLINGS = ["house", "room", "home", "store", "residence", "compound", "yard"]

# label -> (category, aliases)
ACTS = {
    # Before the crime
    "DRINKING": ("before the crime", [
        "drinking session", "drinking spree", "had a drinking", "were drinking", "was drinking",
        "drinking liquor", "drinking gin", "drinking beer", "drinking tuba", "drank", "was drunk", "were drunk",
        "intoxicated",
    ]),
    "ARGUMENT": ("before the crime", [
        "an argument ensued", "argument ensued", "heated argument", "had an argument", "had a heated argument",
        "quarrel", "quarreled", "quarrelled", "quarreling", "altercation", "had a fight", "a fight ensued",
        "commotion", "heated exchange",
    ]),
    "ARMED": ("before the crime", combine(["armed with a", "armed with an", "carrying a"],
                                          ["gun", "knife", "bolo", "pistol", "firearm", "handgun", "ice pick",
                                           "kitchen knife", "revolver"])),
    # Violence
    # The base forms "stab" and "hack" are left out: in "stab wounds" and
    # "hack wounds" they describe injuries found later, not the act.
    "STABBING": ("violence", ["stabbed", "stabbing"]),
    "HACKING": ("violence", ["hacked", "hacking"]),
    "SHOOTING": ("violence", [
        "shot", "shoot", "shoots", "shooting", "fired at", "fired his gun", "fired a gun", "fired the gun",
        "fired his firearm", "gunned down",
    ]),
    "HITTING": ("violence", combine(["hit", "struck", "clubbed", "bludgeoned"], PRONOUNS)
                + ["hit his head", "hit her head", "struck his head", "struck her head"]),
    "MAULING": ("violence", [
        "punched", "punching", "boxed", "mauled", "mauling", "kicked", "kicking", "beat him", "beat her",
        "beat them", "beaten", "fistfight", "fist fight",
    ]),
    "STRANGLING": ("violence", ["strangled", "strangling", "strangulation", "choked", "choking"]),
    # Sexual acts
    "UNDRESSING": ("sexual", [
        "removed her", "took off her", "pulled down her", "removed his pants", "removed his shorts",
        "removed his underwear", "pulled down his", "undressed", "undress her", "lying naked", "naked",
    ]),
    "SEXUAL_ASSAULT": ("sexual", [
        "inserted his penis", "insert his penis", "inserting his penis", "inserted his finger",
        "inserted his fingers", "inserting his finger", "inserting his fingers", "had carnal knowledge",
        "carnal knowledge of", "had sexual intercourse", "sexual intercourse with", "raped", "raped her",
        "mounted her", "went on top of her", "on top of her",
    ]),
    "LASCIVIOUS_ACT": ("sexual", [
        "kissed", "kissing", "fondled", "fondling", "mashed her breasts", "touched her breast",
        "touched her breasts", "touched her vagina", "touched her private", "touched my breast",
        "touched her thighs", "licked",
    ]),
    "PREGNANCY": ("sexual", ["pregnant", "gave birth"]),
    # Property
    "TAKING_PROPERTY": ("property", combine(["took", "grabbed", "snatched"], POSSESSIVES + [""], PROPERTY_OBJECTS)
                        + ["snatched", "snatching", "divested", "carted away", "took away", "stole"]),
    "DECLARING_HOLDUP": ("property", [
        "declared a hold up", "announced a hold up", "this is a hold up", "hold up", "holdup",
    ]),
    "ENTERING_DWELLING": ("property", combine(["entered", "barged into", "broke into"], POSSESSIVES, DWELLINGS)
                          + ["forcibly entered", "barged into", "broke into", "destroyed the door",
                             "forced open"]),
    # Coercion and restraint
    "THREATENING_WITH_WEAPON": ("coercion", combine(["pointed", "poked", "aimed"], ["a", "his", "the"],
                                                    ["gun", "knife", "bolo", "firearm", "pistol", "ice pick"])
                                + ["at gunpoint", "at knifepoint", "holding a knife"]),
    "THREATENING": ("coercion", [
        "threatened to kill", "threatened her", "threatened him", "threatened them", "threatened the victim",
        "threatening her", "threatening him", "threatened",
    ]),
    "RESTRAINING": ("coercion", [
        "tied his hands", "tied her hands", "tied him", "tied her", "hogtied", "blindfolded", "gagged",
        "covered her mouth", "covered his mouth", "dragged", "dragging", "held her hands", "pinned her",
        "pulled her hair",
    ]),
    "ABDUCTING": ("coercion", [
        "abducted", "forced her to board", "forced him to board", "forcibly took her", "held captive",
        "held hostage", "forced her inside", "forced him inside",
    ]),
    "DEMANDING_RANSOM": ("coercion", ["demanded ransom", "ransom money", "asked for ransom", "ransom demand"]),
    # Deception and money
    "DECEIVING": ("deception", [
        "misrepresented", "misrepresenting", "falsely represented", "falsely pretended", "represented herself as",
        "represented himself as", "representing herself as", "representing himself as", "representing that",
        "pretended to be", "pretending to be", "posing as", "posed as", "false pretenses", "false pretences",
    ]),
    "PROMISING": ("deception", [
        "promised", "assured them", "assured her", "assured him", "offered them jobs", "offered jobs",
        "offered her a job", "offered him a job", "offered them work", "job offer", "promise of employment",
    ]),
    "MONEY_RECEIVED": ("deception", combine(["received", "collected"], ["the"], ["amount", "payment", "payments"])
                       + ["received payments", "received the sum", "placement fee", "placement fees",
                          "processing fee", "processing fees"]),
    # Failing to give back money or property, or to deliver what was promised,
    # such as the deployment abroad in illegal recruitment.
    "FAILING_TO_RETURN": ("deception", [
        "failed to return", "failed to deliver", "refused to return", "failed to remit", "failed to account",
        "failed to pay", "never deployed", "were not deployed", "was not deployed", "failed to deploy",
    ]),
    "DEMANDING_RETURN": ("deception", ["despite demand", "despite demands", "demand letter", "formal demand"]),
    "CHECK_DISHONORED": ("deception", [
        "dishonored", "account closed", "insufficiency of funds", "insufficient funds", "drawn against insufficient",
    ]),
    # Drugs: the acts of the accused
    "DRUG_SALE": ("drugs", [
        "sold shabu", "sold marijuana", "selling shabu", "selling marijuana", "selling drugs",
        "selling illegal drugs", "sold the sachet", "handed over the sachet", "handed the sachet",
        "gave the sachet", "handed over a sachet", "handed him a sachet", "gave him a sachet",
        "handed over a plastic sachet", "gave him the sachet", "handed him the sachet",
    ]),
    # After the crime
    "VICTIM_DIED": ("after the crime", [
        "died", "pronounced dead", "dead on arrival", "killed", "lifeless", "to death",
    ]),
    "VICTIM_UNCONSCIOUS": ("after the crime", ["lost consciousness", "fell unconscious", "passed out"]),
    "FLEEING": ("after the crime", [
        "fled", "ran away", "escaped", "left the scene", "sped away", "ran off", "hurriedly left",
    ]),
    "VICTIM_TREATED": ("after the crime", combine(["brought", "rushed", "taken"], ["to the", "to a"], ["hospital"])),
    "REPORTING": ("after the crime", [
        "reported the incident", "reported the matter", "reported to the police", "went to the police",
        "went to the barangay", "filed a complaint", "sworn statement", "police blotter",
        "recorded in the blotter", "entered in the blotter",
    ]),
    "SURRENDERING": ("after the crime", ["surrendered", "voluntarily surrendered", "turned himself in"]),
    # Police procedure, kept apart so the analysis can leave it out
    "TIP_RECEIVED": ("law enforcement", [
        "confidential informant", "informant", "received a report", "received information", "received a tip",
    ]),
    "BUY_BUST": ("law enforcement", [
        "buy bust team", "buy bust operation", "poseur buyer", "pre arranged signal", "prearranged signal",
    ]),
    "MARKED_MONEY": ("law enforcement", [
        "marked money", "buy bust money", "handed the marked money", "gave the marked money",
        "handed over the marked money",
    ]),
    "ARREST": ("law enforcement", ["arrested", "arresting", "apprehended", "placed under arrest", "nabbed"]),
    "BODY_SEARCH": ("law enforcement", [
        "frisked", "body search", "bodily search", "searched his body", "emptied his pockets",
        "empty his pockets",
    ]),
    "MARKING_EVIDENCE": ("law enforcement", ["marked the", "were marked", "was marked", "placed his initials"]),
    "INVENTORY": ("law enforcement", ["inventory", "photographed", "took photographs"]),
    "EVIDENCE_TURNOVER": ("law enforcement", ["turned over", "turnover"]),
    "LAB_EXAMINATION": ("law enforcement", [
        "crime laboratory", "laboratory examination", "chemistry report", "tested positive", "forensic chemist",
        "qualitative examination",
    ]),
    "MEDICAL_EXAMINATION": ("law enforcement", [
        "autopsy", "post mortem", "medico legal", "medical examination", "physical examination",
        "genital examination",
    ]),
    "IDENTIFICATION": ("law enforcement", [
        "positively identified", "identified the accused", "police line up", "cartographic sketch",
    ]),
    # Phrases that contain an act word but describe an injury found later,
    # usually in an autopsy or medical report. Matching them first, as the
    # longest match, keeps "hacking" in "hacking wound" from being read as
    # the act. The analysis leaves this category out.
    "NOT_AN_ACT": (IGNORED_CATEGORY, [
        "hacking wound", "hacking wounds", "stabbing wound", "stabbing wounds", "shooting wound",
        "mauling injuries",
    ]),
}


def build_act_lexicon():
    rows = [
        {"alias": alias, "label": label, "category": category, "source": SOURCE}
        for label, (category, aliases) in ACTS.items()
        for alias in aliases
    ]
    acts = pd.DataFrame(rows)
    repeated = acts.loc[acts["alias"].duplicated(), "alias"].tolist()
    if repeated:
        raise ValueError(f"These act aliases appear more than once: {repeated}")
    acts["ngram_len"] = acts["alias"].map(lambda alias: len(tokenize(alias)))
    return acts[COLUMNS]


def main():
    acts = build_act_lexicon()
    ACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    acts.to_csv(ACTS_PATH, index=False)
    print(f"{len(acts)} act aliases, {acts['label'].nunique()} acts, longest {acts['ngram_len'].max()} words")
    print(acts.groupby("category")["label"].nunique().to_string())
    print(f"\nSaved to {ACTS_PATH}")


if __name__ == "__main__":
    main()
