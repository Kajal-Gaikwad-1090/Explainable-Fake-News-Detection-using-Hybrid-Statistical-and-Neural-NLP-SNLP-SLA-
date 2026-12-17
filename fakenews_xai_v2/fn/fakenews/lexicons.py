"""Seed linguistic lexicons (the 'known' indicators). The discovery module looks
for indicators that are NOT covered by these lists."""
EMOTION = set("""shocking outrage outraged terrifying horrific horrifying devastating furious disgusting
heartbreaking incredible unbelievable insane evil disaster nightmare panic terrified scandal betrayal
traitor hate fear angry rage explosive stunning appalling sickening brutal chilling""".split())
SENSATIONAL = set("""breaking exposed bombshell secret secretly revealed miracle coverup conspiracy hoax exclusive
leaked banned viral truth hiding hidden""".split())
UNCERTAINTY = set("""allegedly reportedly apparently supposedly maybe perhaps might could possibly rumored
unconfirmed insiders seems appears claimed claims sources""".split())
ABSOLUTIST = set("""always never everyone nobody totally absolutely completely undeniable proven definitely
certainly entirely nothing""".split())
SUPERLATIVE = set("worst best greatest biggest largest deadliest ultimate unprecedented historic".split())
ATTRIBUTION = set("""according said stated announced reported spokesperson officials statement confirmed data
study report published""".split())
PRONOUNS = set("you your we our us i my".split())
CLICKBAIT = ["you won't believe", "what happens next", "this is why", "will blow your mind", "must see",
             "share this", "they don't want you"]
STOP = set("""the a an of to in and or is are was were be been it its this that these those for on at by with as from
but not no so than then there their they them he she his her we you i our your will would can has have had do does
did just all any about into over after before who what which when where how also more most other some such only
too very out up down off""".split())
SEED_ALL = EMOTION | SENSATIONAL | UNCERTAINTY | ABSOLUTIST | SUPERLATIVE
