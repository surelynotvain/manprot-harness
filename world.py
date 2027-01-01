"""The persistent world of a Dungeon story: health, items, party, places, people and what the player did.

A model as small as MP-02 is not reliable enough to keep these records, so nothing here asks it. The rules read the story
text itself, in English, and the player can change every entry in the World panel. Each part of a story is saved with the
world as it was after it, so erasing or retrying a part also takes back what it changed.
"""

from __future__ import annotations

import copy
import re

ITEMS, PEOPLE, PLACES, DEEDS = 24, 24, 24, 40        # how many of each are kept
MEMORIES = 4                                         # of one person
TEXT = 160                                           # characters of one entry

_NAME = r"[A-Z][a-zà-ÿ]+(?:['’-][A-Z]?[a-zà-ÿ]+)?"
NAME = rf'{_NAME}(?: {_NAME})?'
NOT_NAMES = set('''The You Your Yours It Its He She They Them Their His Her Him Hers I A An In On At And But Or So Then There
Here What When Where Who Why How Which As If No Yes Not This That These Those We Us Our My Me Mine For From With Without
Behind Before After Above Below Under Over Inside Outside Beside Between Through Across Along Around Down Up Out Off Once Now
Just Only Even Still Yet Too Very Maybe Perhaps Suddenly Somewhere Something Someone Nothing Nobody Everyone Everything
Another Every Each Both All Some Any Most Many Few One Two Three Four Five Six Seven Eight Nine Ten First Last Next Finally
Meanwhile Later Soon Tonight Today Tomorrow Yesterday Morning Evening Night Midnight Dawn Dusk Rain Snow Wind Fog Silence
Darkness Light Blood Water Fire Smoke Dust Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March
April May June July August September October November December God Gods Hello Hey Hi Oh Ah Well Please Thanks Thank Sorry
Good Bad Great Okay Ok Stop Wait Look Listen Come Go Run Take Give Help Let Do Does Did Is Are Was Were Be Been Can Could
Will Would Should Must May Might Have Has Had Welcome Careful Quick Quickly Slowly Carefully English French Polish'''.split())
TITLES = r'(?:Captain|Doctor|Dr|Lord|Lady|Sir|King|Queen|Prince|Princess|Master|Mistress|Father|Mother|Brother|Sister|Uncle|Aunt|Old|Professor|Sergeant|Officer|Agent|Commander|Mr|Mrs|Ms|Miss)\.?'
PERSON = rf'(?:{TITLES} )?{NAME}'

ACTS = (r'(?:says?|said|asks?|asked|nods?|nodded|whispers?|whispered|replies|replied|answers?|answered|smiles?|smiled|shakes?|'
        r'shook|looks?|looked|turns?|turned|sighs?|sighed|laughs?|laughed|grins?|frowns?|shrugs?|stares?|stared|watches|watched|'
        r'speaks?|spoke|shouts?|shouted|yells?|growls?|mutters?|murmurs?|calls|cries|waves?|points?|steps?|walks?|runs?|stands?|'
        r'sits?|leans?|picks?|takes?|took|gives?|gave|hands?|holds?|opens?|closes?|pulls?|pushes|puts?|raises?|lowers?|draws?|'
        r'follows?|joins?|leads?|helps?|waits?|wants?|needs?|knows?|seems?|appears?|hesitates?|pauses?|continues?|agrees?|refuses?|'
        r'leaves?|left|dies|died|falls?|is|was|has)')
THINGS = ('key|keys|keycard|sword|longsword|shortsword|dagger|knife|axe|hammer|mace|spear|bow|crossbow|arrow|arrows|quiver|'
          'shield|helmet|armour|armor|cloak|coat|jacket|boots|gloves|hat|mask|robe|ring|amulet|necklace|pendant|locket|medallion|'
          'bracelet|crown|gem|gemstone|jewel|ruby|emerald|diamond|sapphire|crystal|stone|orb|coin|coins|gold|silver|money|cash|'
          'purse|wallet|pouch|bag|backpack|satchel|suitcase|briefcase|box|chest|case|map|letter|note|notebook|book|journal|diary|'
          'scroll|parchment|paper|papers|photo|photograph|picture|ticket|card|badge|passport|envelope|package|parcel|file|folder|'
          'rope|chain|hook|lockpick|lockpicks|crowbar|wrench|screwdriver|toolkit|tool|tools|shovel|pickaxe|lantern|lamp|torch|'
          'flashlight|candle|matches|lighter|flare|potion|vial|flask|bottle|canteen|waterskin|medicine|pills|bandage|bandages|'
          'medkit|syringe|herb|herbs|antidote|food|bread|apple|meat|rations|gun|pistol|revolver|rifle|shotgun|bullet|bullets|'
          'ammo|ammunition|grenade|blaster|phone|radio|walkie-talkie|laptop|tablet|camera|watch|compass|binoculars|telescope|'
          'drive|chip|battery|fuse|scanner|device|remote|staff|wand|rod|cane|walking stick|flute|lute|guitar|violin|horn|whistle|'
          'bell|doll|statuette|figurine|feather|flower|rose|seed|seeds|egg|bone|skull|tooth|claw|scale|blanket|tent|umbrella')
THING = rf"(?P<thing>(?:(?!and |or |the |an? |your |his |her |their |of |with |to |from )[\w'’-]+ ){{0,3}}?(?:{THINGS}))\b(?! (?:{THINGS})\b)(?! of (?:the )?(?:light|wind))"
DET = r"(?:an?|the|some|your|my|his|her|their|its|this|that|one|two|three|four|five|six|a few|a pair of|a set of|a bag of|a bottle of)"
OBJECT = rf'{DET} {THING}'
AT = ('village|town|city|castle|keep|fortress|tower|temple|church|chapel|cathedral|monastery|abbey|crypt|tomb|graveyard|cemetery|'
      'cave|cavern|mine|tunnel|dungeon|cellar|basement|ruins|forest|woods|wood|jungle|swamp|marsh|desert|mountain|mountains|hill|'
      'valley|meadow|field|farm|farmhouse|cottage|cabin|hut|barn|mill|inn|tavern|bar|pub|hotel|motel|house|mansion|manor|palace|'
      'hall|great hall|library|kitchen|bedroom|attic|study|garden|courtyard|square|market|marketplace|shop|store|warehouse|'
      'factory|office|police station|station|train|subway|airport|hospital|school|university|museum|theatre|theater|prison|'
      'cell|harbour|harbor|docks|dock|pier|beach|shore|island|ship|boat|deck|bridge|river|lake|road|street|alley|park|camp|'
      'campfire|outpost|bunker|shelter|laboratory|lab|reactor|airlock|cockpit|engine room|cargo bay|control room|medbay|corridor|'
      'hallway|lobby|apartment|flat|rooftop|roof|garage|gate|arena|throne room|vault|sewer|sewers|lighthouse|clearing')
SPOT = rf"(?P<spot>(?:(?!and |or |the |an? |your |his |her |their |of |with |to |from )[\w'’-]+ ){{0,2}}?(?:{AT})(?: of {NAME})?)\b"
GOES = (rf"\b[Yy]ou (?:\w+ly )?(?:enter|reach|leave [^.]{{0,40}} for|arrive (?:at|in)|come (?:to|into|upon)|find yourself (?:in|at|on)|"
        r"(?:are|stand|wake up|wake|wait|hide|sit) (?:\w+ )?(?:in|inside|at|on|before|outside|in front of)|"
        r"(?:go|walk|step|run|head|climb|ride|drive|sail|return|travel|follow [^.]{0,30}|slip|sneak|hurry|descend|crawl|move|march|drift|"
        r"push [^.]{0,20}) (?:\w+ )?(?:into|to|inside|onto|towards?|through|in|back to|down to|up to|out to))")
BODY = ('arms?|legs?|hands?|feet|foot|shoulders?|chest|back|head|face|neck|throat|side|ribs|stomach|skin|flesh|knees?|thighs?|'
        'fingers?|ankles?|wrists?|cheeks?|forehead|belly')
HITS = (r'(?:bites?|cuts?|slashes|slices|stabs?|claws?|hits?|strikes?|burns?|tears?|grazes?|pierces?|scratches|stings?|kicks?|punches|'
        r'shoots?|crushes|smashes|whips?|batters?|sears?|rips?|digs?|sinks? (?:its|his|her|their) \w+|slams?|knocks?)')
HURT = [re.compile(p, re.I) for p in (
    rf'\b{HITS}\b[^.!?"“”]{{0,40}}\b(?:your (?:\w+ )?(?:{BODY})|you)\b(?! (?:hear|see|feel|turn|look|as|with a (?:look|smile)))',
    r'\byou(?:\'re|’re| are) (?:\w+ )?(?:wounded|hurt|bleeding|injured|burned|burnt|stabbed|shot|poisoned)\b',
    r'\bblood (?:runs|drips|pours|flows|trickles|seeps|soaks)\b[^.!?]{0,40}\byour\b',
    r'\b(?:sharp |burning |searing )?pain (?:shoots|flares|explodes|spreads|burns|tears|stabs|rips|runs)\b',
    r'\byour (?:\w+ )?(?:wound|leg|arm|ankle|wrist|rib|ribs|shoulder)s? (?:breaks?|snaps?|cracks?|bleeds?|is broken|are broken)\b',
)]
GRAVE = re.compile(r'\b(?:badly|deep|deeply|severely|gravely|stabs?|stabbed|shot|crushes|pierces?|breaks?|broken|snaps?)\b', re.I)
SPARED = re.compile(r"\b(?:miss(?:es)?|almost|nearly|barely|narrowly|would|could|might|dodge|block|avoid|not|never|n['’]t|if)\b", re.I)
HEALS = re.compile(rf'\b(?:bandages?|heals?|stitch(?:es)?|treats?|tends?(?: to)?|cleans?|dresses)\b[^.!?]{{0,30}}\b(?:your (?:\w+ )?(?:wounds?|{BODY})|you)\b'
                   r'|\byour (?:\w+ )?wounds? (?:close|closes|heal|heals|knits?)\b|\byou (?:feel|are) (?:\w+ )?(?:better|healed|stronger)\b'
                   r'|\byou (?:drink|swallow|take) [^.!?]{0,30}\b(?:potion|medicine|antidote|pills)\b', re.I)
RESTS = re.compile(r'\byou (?:sleep|rest|fall asleep|lie down to sleep)\b', re.I)
DIES = re.compile(r'\byou (?:die|are dead|bleed to death|have died|take your last breath)\b', re.I)
WANTS = re.compile(r"\bI (?:want|need|must|have to|am looking for|['’]m looking for|will find|will not rest|swore|promised)\b[^.!?\"”]{3,120}", re.I)
COMES = r'(?:joins you|comes with you|comes along|goes with you|follows you|travels with you|walks beside you|falls in beside you|agrees to (?:come|go|join|travel))'
PARTS = r'(?:leaves you|stays behind|dies|is dead|is killed|runs away|runs off|says goodbye|walks away|goes (?:his|her|their) own way|disappears|vanishes)'


def empty() -> dict:
    return {'name': '', 'health': 100, 'items': [], 'party': [], 'place': '', 'places': [], 'people': [], 'deeds': []}


def short(text: str, limit: int = TEXT) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rsplit(' ', 1)[0].rstrip(',;:') + '…'


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r'(?<=[.!?…])["”’]?\s+|\n+', text) if part.strip()]


def condition(health: int) -> str:
    return ('unhurt' if health >= 95 else 'a little hurt' if health >= 70 else 'wounded' if health >= 40
            else 'badly wounded' if health >= 15 else 'close to death' if health > 0 else 'dead')


def clean(world) -> dict:
    """A world from the page or from a file, with every field checked and kept to its size."""
    world = world if isinstance(world, dict) else {}
    result = empty()
    health = world.get('health')
    result['health'] = max(0, min(100, int(health))) if isinstance(health, (int, float)) and not isinstance(health, bool) else 100
    for key in ('name', 'place'):
        result[key] = short(world.get(key) or '', 60) if isinstance(world.get(key) or '', str) else ''
    for key, limit in (('items', ITEMS), ('party', 8), ('places', PLACES), ('deeds', DEEDS)):
        rows = world.get(key) if isinstance(world.get(key), list) else []
        result[key] = [short(row, TEXT if key == 'deeds' else 60) for row in rows if isinstance(row, str) and row.strip()][-limit:]
    for person in world.get('people') if isinstance(world.get('people'), list) else []:
        if isinstance(person, dict) and isinstance(person.get('name'), str) and person['name'].strip():
            memories = person.get('memories') if isinstance(person.get('memories'), list) else []
            result['people'].append({
                'name': short(person['name'], 60), 'goal': short(person.get('goal') if isinstance(person.get('goal'), str) else ''),
                'memories': [short(row) for row in memories if isinstance(row, str) and row.strip()][-MEMORIES:]})
    result['people'] = result['people'][-PEOPLE:]
    return result


def _named(name: str) -> bool:
    words = re.sub(rf'^{TITLES} ', '', name).split()
    return bool(words) and not any(word in NOT_NAMES for word in words)


def _spoken(sentence: str) -> str:
    return re.sub(r'["“][^"“”]*["”]?', ' ', sentence)


def _people(text: str, world: dict, places: set[str]) -> list[str]:
    """The names of people in this text, as they are written first."""
    found = []
    patterns = (rf'\b({PERSON})(?=,? {ACTS}\b)', rf"\b(?:named|name is|name's|I am|I['’]m|by the name of) ({PERSON})\b",
                rf'\b{ACTS} ({PERSON})(?=[,.!?]|$)', rf'\b(?:ask|tell|follow|thank|attack|kiss|hug|help|trust|call|greet|face|fight) ({PERSON})\b')
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            name = match[1]
            while ' ' in name and name.split()[0] in NOT_NAMES and name.split()[0] != 'Old':
                name = name.split(' ', 1)[1]                # "But Tom says"
            if _named(name) and name not in found and name.split()[-1] not in places:
                found.append(name)
    for person in world['people']:                          # people already known count wherever they are named
        if re.search(rf"\b{re.escape(person['name'].split()[-1])}\b", text) and person['name'] not in found:
            found.append(person['name'])
    me = world['name'].split()
    return [name for name in found if not set(name.split()) & set(me)]


def _known(name: str, people: list[dict]) -> dict | None:
    """'Maren' and 'Maren Holt' are one person."""
    words = name.split()
    return next((row for row in people if row['name'] == name or words[0] in row['name'].split() or words[-1] in row['name'].split()), None)


def _head(item: str) -> str:
    return item.split()[-1].lower()


def _gain(world: dict, thing: str):
    thing = short(re.sub(r"^(?:same|other|own|small piece|very)\s+", '', thing.strip()), 60)
    for i, have in enumerate(world['items']):
        if _head(have) == _head(thing):
            a, b = set(have.lower().split()), set(thing.lower().split())
            if a <= b or b <= a:
                world['items'][i] = max(have, thing, key=len)
                return
    world['items'] = [*world['items'], thing][-ITEMS:]


def _lose(world: dict, thing: str):
    same = [have for have in world['items'] if _head(have) == _head(thing)]
    if same:
        words = set(thing.lower().split())
        world['items'].remove(max(same, key=lambda have: len(words & set(have.lower().split()))))


def _listed(text: str) -> list[str]:
    """'a hunting bow, a lantern and your brother's silver ring' as single things."""
    return [match['thing'] for match in re.finditer(rf"(?:^|, |,? and |with ){DET} (?:{_NAME}['’]s |\w+['’]s )?{THING}", text)]


def observe(world: dict, move: str, text: str, kind: str = 'do') -> dict:
    """The world after the player's move and the part of the story that followed it."""
    world = copy.deepcopy(world)
    lines = [(True, line) for line in sentences(move)] + [(False, line) for line in sentences(text)]
    whole = f'{move}\n{text}'
    if not world['name'] and (me := re.search(rf"\b[Yy]ou(?: are|['’]re) ({NAME})(?=[,.]| and\b)", whole)) and _named(me[1]):
        world['name'] = me[1]

    # Where the player is. The last place wins.
    places = set()
    for match in re.finditer(rf'\b(?:{AT}) of ({NAME})', whole):
        places.update(match[1].split())
    for _, line in lines:
        said = _spoken(line)
        for match in re.finditer(GOES + rf' (?:an?|the|its|his|her|their|your) {SPOT}', said):
            world['place'] = match['spot']
        for match in re.finditer(GOES + rf' ({NAME})(?=[,.!?]|$| and\b)', said):
            if _named(match[1]) and not _known(match[1], world['people']):
                world['place'] = match[1]
                places.update(match[1].split())
    if world['place']:
        world['places'] = [*(row for row in world['places'] if row.lower() != world['place'].lower()), world['place']][-PLACES:]
    for place in world['places']:
        places.update(word for word in place.split() if word[0].isupper())

    # What the player gets and loses.
    for mine, line in lines:
        said = _spoken(line)
        if re.search(r"\b(?:not|never|n['’]t|no longer|almost|if|try to|tries to|would|could)\b", said, re.I):
            continue
        for match in re.finditer(r'\b[Yy]ou (?:carry|have|hold|wear|are carrying|are wearing|own)\b(?P<list>[^.!?]+)', said):
            for thing in _listed(match['list'].strip()):
                _gain(world, thing)
        for pattern in (rf'\b(?:hands?|gives?|passes|tosses|throws|lends|slides) you {OBJECT}',
                        rf'\b(?:presses|puts|places|slips) {OBJECT} (?:in|into) your (?:hands?|palm|pocket|bag)',
                        rf'\b[Yy]ou (?:\w+ly )?(?:take|pick up|grab|pocket|get|receive|collect|snatch|steal|buy|put on|find|unhook|pull out)(?: out| up| back)? {OBJECT}'):
            for match in re.finditer(pattern, said):
                _gain(world, match['thing'])
        for pattern in (rf'\b[Yy]ou (?:\w+ly )?(?:drop|lose|throw away|leave behind|hand over|sell|eat|drink|burn|give away) {OBJECT}',
                        rf'\b[Yy]ou (?:give|hand|throw|toss|pass) (?:him|her|them|it|{NAME}|the [\w ]{{2,20}}?|an? [\w ]{{2,20}}?) {OBJECT}',
                        rf'\b[Yy]ou (?:give|hand|throw|toss|pass|return) {OBJECT} (?:to|at|back)\b',
                        rf'\b(?:takes|steals|snatches|grabs|rips) your {THING}',
                        rf'\b[Yy]our {THING} (?:breaks|shatters|is gone|is broken|lies broken|burns up|falls into|is lost|snaps|slips from)'):
            for match in re.finditer(pattern, said):
                _lose(world, match['thing'])

    # Health: at most one wound and one cure for each part.
    harm = cure = 0
    for mine, line in lines:
        said = _spoken(line)
        if any(pattern.search(said) for pattern in HURT) and not SPARED.search(said) and not mine:
            harm = max(harm, 30 if GRAVE.search(said) else 15)
        if HEALS.search(said) and not SPARED.search(said):
            cure = max(cure, 30)
        elif RESTS.search(said) and not SPARED.search(said):
            cure = max(cure, 15)
    world['health'] = max(5 if world['health'] else 0, min(100, world['health'] + cure) - harm)
    if any(DIES.search(_spoken(line)) for mine, line in lines if not mine):
        world['health'] = 0

    # People: what they did or said, what they want, and who travels with the player.
    here = _people(whole, world, places)
    told = [line for mine, line in lines if not mine]
    for name in here:
        person = _known(name, world['people'])
        if person is None:
            person = {'name': name, 'goal': '', 'memories': []}
            world['people'] = [*world['people'], person][-PEOPLE:]
        last = rf"\b{re.escape(name.split()[-1])}\b"
        mine = move if kind != 'say' and re.search(last, move) else ''
        at = next((i for i, row in enumerate(told) if re.search(last, row)), None)
        # A first meeting says who someone is, often in the sentence after the name.
        line = mine or ('' if at is None else ' '.join(told[at:at + (1 if person['memories'] else 2)]))
        if line and short(line) not in person['memories']:
            kept = [*person['memories'], short(line)]
            person['memories'] = kept if len(kept) <= MEMORIES else [kept[0], *kept[1 - MEMORIES:]]
        wish = next((match for row in re.split(r'\n+', text) if re.search(last, row) or len(here) == 1
                     for match in [WANTS.search(row)] if match), None)
        if wish and (len(here) == 1 or re.search(last, text[max(0, text.find(wish[0]) - 160):text.find(wish[0]) + len(wish[0]) + 60])):
            person['goal'] = short(wish[0])
        if re.search(rf'{last} (?:\w+ )?{PARTS}', text):
            world['party'] = [row for row in world['party'] if row != person['name']]
        elif person['name'] not in world['party'] and (
                re.search(rf'{last} (?:\w+ )?{COMES}', text) or (len(here) == 1 and re.search(r'\b[Tt]ogether,? you\b|\byou (?:both|two)\b', text))
                or (re.search(last, move) and re.search(r'\b(?:come with|join|follow|go with|travel with)\b', move)
                    and re.search(rf"{last}[^.!?]{{0,60}}\b(?:nods|agrees|smiles and|follows)\b|\b(?:I['’]ll come|I will come|I['’]m coming|let['’]s go|lead the way)\b", text, re.I))):
            world['party'] = [*world['party'], person['name']][-8:]
    if move and kind in ('do', 'story'):
        world['deeds'] = [*world['deeds'], short(move, 120)][-DEEDS:]
    return world


def facts(world: dict, recent: str, older: int) -> str:
    """What the narrator is told about the world: only what matters for the scene that `recent` tells about.
    older: how many of the deeds are no longer in the story text the narrator reads."""
    lines = []
    if world['health'] < 95:
        lines.append(f'The player is {condition(world["health"])} ({world["health"]} of 100 health).')
    if world['items']:
        lines.append('The player carries: ' + ', '.join(world['items'][-12:]) + '.')
    if world['party']:
        lines.append('Travelling with the player: ' + ', '.join(world['party']) + '.')
    if world['place']:
        lines.append(f'Place: {world["place"]}.')
    for person in world['people']:
        if person['name'] in world['party'] or re.search(rf"\b{re.escape(person['name'].split()[-1])}\b", recent):
            about = ' '.join(person['memories'][:1] + person['memories'][1:][-1:])
            goal = f' {person["name"]}’s goal, in their own words: “{person["goal"]}”.' if person['goal'] else ''
            if about or goal:
                lines.append(f'{person["name"]}: {about}{goal}')
    past = world['deeds'][:older][-6:]
    if past:
        lines.append('Earlier, this happened: ' + ' '.join(past))
    return '\n'.join('- ' + line for line in lines)
