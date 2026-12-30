"""Data generation and gold annotation only. Inference has no access to the splits."""
import hashlib
import random
import re
import unicodedata

TRAIN = """Anika Berta Becca Callie Corin Camila Daria Daphne Daren Elyse Enzo Franny
Gilly Ginny Hedy Ilona Ilya Josie Jolie Jasmin Keira Kora Liana Leila Lucca Maren
Milo Naomi Nisha Niamh Oona Orin Rahul Rayna Remy Rowena Selena Sloane Sylvie Trina
Ulla Vivi Willa Xena Yara Yuna Zara Zoya""".split()
TEST = """Aiden Anya Ayla Adela Alina Ashlyn Bria Briony Briar Bonny Chloe Chaz
Cleo Cara Cassie Dora Elsa Eileen Elise Elora Enid Fleur Frida Gail Hallie Hailey
Ines Jada Joanie Kayla Kiara Kyla Lola Lexi Mila Maisie Maeve Margo Nell Noelle
Opal Orla Renee Rina Samir Silas Sadie Talia""".split()
REL = ['mentor', 'friend', 'partner']
# x owns a directed relation, y holds the role. Both orders occur during fitting.
WRITES = [
    ['{x} has {y} as a {r}.', '{x} considers {y} a {r}.', 'The {r} of {x} is {y}.',
     'For {x}, {y} now acts as a {r}.', 'For {x}, {y} serves as a trusted {r}.',
     '{x} now counts {y} as a close {r}.', 'The {r} assigned to {x} is {y}.',
     '{x} counts {y} as a {r}.', 'The {r} chosen by {x} is {y}.',
     '{x} picked {y} as a trusted {r}.', 'For {x}, {y} is a {r}.',
     '{x} now sees {y} as a {r}.'],
    ['For {x}, {y} now serves as a {r}.', 'The new {r} assigned to {x} is {y}.',
     '{x} now counts {y} as a trusted {r}.']
]
REVERSED = [
    ['{y} was chosen as a {r} by {x}.', '{y} was selected by {x} as a {r}.',
     '{y} was picked as a trusted {r} by {x}.', '{y} is the {r} of {x}.',
     '{y} is a {r} for {x}.', 'As a {r}, {y} works for {x}.',
     'As a {r}, {y} was selected by {x}.', '{y} now serves as a {r} for {x}.',
     '{y} is the {r} named by {x}.', '{y} was named by {x} as a {r}.',
     'As a {r}, {y} now acts on behalf of {x}.', '{y} acts as a {r} for {x}.'],
    ['{y} was selected as a trusted {r} by {x}.', 'As a {r}, {y} was chosen by {x}.',
     '{y} is the new {r} picked by {x}.', '{y} now works as a {r} for {x}.']
]
QUESTIONS = [
    ['Who is the {r} of {x}?', 'Can you name the {r} of {x}?',
     'Who serves as the {r} of {x}?', 'What is the name of the {r} of {x}?',
     'Do you know the {r} of {x}?', 'Please tell me the {r} of {x}?'],
    ['Could you tell me who serves as the {r} of {x}?',
     'Do you know the name of the {r} of {x}?']
]
NEG = [
    'For now, the new plan is a secret.', 'Who has the map?', 'Do you know the time?',
    'The work assigned to me counts as a test.', 'Could the author be trusted?',
    'Can you tell me who serves on the board?', 'The person considers a new role.',
    'The name of the town is hard to say.', 'Do you know a friend of mine?',
    'The mentor is here.', 'Who is a good partner?', 'The trusted partner left.',
    'For once the plan worked!', 'Can you tell me a story?', 'The day is over.',
    'Is the new plan ready?', 'Who was picked by the board?', 'As a rule, it works.',
    'Could you tell me who has a map?', 'Who do you know?', 'My friend is here!',
    'The new mentor and the partner arrived.', 'Do you know the name of the town?'
]
SUITES = ['one','two','three','overwrite','passive']


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def validate():
    check(len(set(TRAIN+TEST))==96 and len(TRAIN)==len(TEST)==48,'vocab')
    check(all(x.isalpha() and x.isascii() and 4<=len(x)<=7 for x in TEST+TRAIN),'name')
    for items in [WRITES,REVERSED,QUESTIONS]:
        check(set(items[0]).isdisjoint(items[1]),'template')
    for templates,reverse in [(WRITES,False),(REVERSED,True)]:
        for split in templates:
            check(all((s.index('{y}')<s.index('{x}'))==reverse for s in split),'orientation')


def check_train(raw):
    words=set(re.findall(rb'[a-z]+',raw.lower()))
    check(not any(w.lower().encode() in words for w in TRAIN+TEST),'Wiki train overlap')


def fact(rng,test,x,r,y,reverse=False):
    return rng.choice((REVERSED if reverse else WRITES)[test]).format(x=x,y=y,r=REL[r])


def query(rng,test,x,chain):
    r=' of the '.join(REL[i] for i in reversed(chain))
    return rng.choice(QUESTIONS[test]).format(x=x,r=r)


def training_rows(seed):
    """Four short clauses per example with explicit source, destination and event labels."""
    rng=random.Random(seed+7000)
    for _ in range(4096):
        fields=[]
        for rev in (False,True):
            x,y=rng.sample(TRAIN,2)
            fields.append((fact(rng,0,x,rng.randrange(3),y,rev),x,y,1))
        x=rng.choice(TRAIN)
        q=query(rng,0,x,rng.choices(range(3),k=rng.randint(1,3)))
        fields.extend([(q,x,'',2),(rng.choice(NEG),'','',0)])
        rng.shuffle(fields)
        text=' '.join(s for s,*_ in fields)
        check(len(text)<=256,'episode')
        yield text,fields


def offset_of(sentence,word):
    found=list(re.finditer(r'(?<!\w)'+re.escape(word)+r'(?!\w)',sentence))
    check(len(found)==1,'unique whole word required')
    return found[0].start()


def substitute(text,offset,old,new):
    stop=offset+len(old)
    check(len(new)==len(old) and old.isalpha() and new.isalpha() and text[offset:stop]==old,'edit')
    check((not offset or not (text[offset-1].isalnum() or text[offset-1]=='_')) and
          (stop==len(text) or not (text[stop].isalnum() or text[stop]=='_')),'word edges')
    return text[:offset]+new+text[stop:]


def pool(raw,exclude=None):
    text=unicodedata.normalize('NFKD',raw.decode()).encode('ascii','ignore').decode()
    text=re.sub(r'[^A-Za-z0-9 ,;:!?."\'()-]+',' ',text.replace('@-@','-'))
    text=re.sub(r' +([.,;:?!])',r'\1',re.sub(' +',' ',text))
    by_size={}
    for s in re.split(r'(?<=[.?!]) ',text):
        if (25<=len(s)<=380 and s[0].isupper() and s[-1] in '.?!'
            and s.count(' ')>=4 and not set(re.findall('[A-Za-z]+',s)).intersection(TRAIN+TEST if exclude is None else exclude)):
            by_size.setdefault(len(s)+1,[]).append(s+' ')
    return by_size


def filler(rng,p,n):
    out=''
    while n>300:
        k=rng.randint(90,210)
        if k in p:
            out+=rng.choice(p[k])
            n-=k
    if n in p:
        return out+rng.choice(p[n])
    for k in range(n//2,24,-1):
        if k in p and n-k in p:
            return out+rng.choice(p[k])+rng.choice(p[n-k])
    raise ValueError(('gap',n))


def generate(seed,t,d,suite,p,count=128):
    """Each matched edit replaces the last edge destination and nothing else."""
    rng=random.Random(1000000*seed+10*t+SUITES.index(suite))
    for pair in range(count):
        h=[1,2,3,1,1+pair%2][SUITES.index(suite)]
        names=rng.sample(TEST,36)
        chain=rng.choices(range(3),k=h)
        x=names[0]
        latest=suite=='overwrite'
        stale=names[4] if latest else ''
        y=names[h]
        other=rng.choice([z for z in TEST if len(z)==len(y) and z not in names[:5]])
        unused=[z for z in TEST if z not in names[:5]+[other]]
        rng.shuffle(unused)
        edges=[(names[i],r,names[i+1]) for i,r in enumerate(chain)]
        if latest:
            edges.insert(0,(x,chain[0],stale))
        decisive=len(edges)-1
        edges.append((x,(chain[0]+1)%3,unused.pop()))
        while len(edges)<16:
            edges.append((unused.pop(),rng.randrange(3),unused.pop()))
        order=list(range(1,16))
        rng.shuffle(order)
        order.insert(0,0)
        q=query(rng,1,x,chain)
        prefix=''
        gold=[]
        for j,i in enumerate(order):
            a,r,b=edges[i]
            reverse=False
            if suite=='passive':
                # One-hop reversed. Two-hop rotates reversed/active, active/reversed, both.
                reverse=(h==1 or (pair//2)%3 in (i,2)) if i<h else bool(rng.randrange(2))
            s=fact(rng,1,a,r,b,reverse)
            end=t-d if not j else t-d+j*(d-len(q)-1)//16+rng.randint(-35,35)
            prefix+=filler(rng,p,end-len(s)-len(prefix))
            if i==decisive:
                offset=len(prefix)+offset_of(s,b)
            prefix+=s+' '
            gold.append([len(prefix)-2,a,[r],b])
        prefix+=filler(rng,p,t-len(q)-len(prefix))+q
        gold.append([t-1,x,chain,''])
        check(len(prefix)==t and prefix.isascii() and prefix.isprintable() and
              not set('|~').intersection(prefix) and gold[0][0]==t-1-d,'format')
        for variant,target in enumerate([y,other]):
            text=substitute(prefix,offset,y,target)
            labels=[row.copy() for row in gold]
            labels[order.index(decisive)][3]=target
            yield text.encode(),dict(pair=pair,variant=variant,gold=labels,target=target,
                stale=stale,offset=offset,pin=hashlib.sha256(text.encode()).hexdigest())


validate()
