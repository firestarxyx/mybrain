"""
Hand-authored discriminability benchmark for comparing embedding approaches
(symmetric OpenAI text-embedding-3-large vs. asymmetric qwen3-embedding via
Ollama) on this project's actual query<->summary retrieval shape.

Each item: one short, conversational QUERY (styled like llm_route_filters'
clean_query output -- terse, not a full sentence) and 6 candidate texts
styled like real stored summaries (narrative prose, per build_global_summary_prompt
/ build_user_summary_prompt's actual output register):

  - ideal: the one candidate that actually answers the query
  - near_miss: same topic/person, but doesn't answer the specific question
    (tests whether the embedding can tell "about the same thing" apart from
    "answers this") -- deliberately LOW lexical overlap with the query, to
    isolate topical confusion from surface-level word matching
  - echo_distractor: a reaction-style line ("wait, X got engaged??") that is
    HIGH lexical/semantic overlap with the query but carries strictly less
    information than `ideal` -- just confirms the premise instead of
    answering it. This is the realistic messaging-app failure mode: a
    reaction text echoing the query's own wording can score artificially
    high on cosine similarity purely from surface overlap, even though it
    answers nothing. Distinct from near_miss, which is topically adjacent
    but NOT an echo of the query's phrasing.
  - distractor x3: unrelated content, each sharing a token or two (a name,
    a common word) with the query, to stress lexical-overlap false positives

A good embedding approach should rank `ideal` #1 for every item. Ranking
`near_miss` or `echo_distractor` above a plain `distractor` (but below
`ideal`) is the secondary signal to watch -- confusing ideal with a plain
distractor is the most serious failure; echo_distractor outranking ideal is
the specific "fooled by surface overlap" failure this field is meant to catch.
"""

BENCHMARK_ITEMS = [
    {
        "label": "moving_date",
        "query": "when's Sarah moving apartments",
        "ideal": "Sarah confirmed she's moving apartments on March 15th and asked for help finding a new couch before then.",
        "near_miss": "Sarah mentioned she's been apartment hunting for a while and is frustrated with how expensive everything is in the city right now.",
        "echo_distractor": 'Mike reacted with "wait Sarah\'s actually moving??" when he saw the news pop up in the group chat.',
        "distractors": [
            "Mike and Priya talked about getting dinner this weekend, maybe trying the new ramen place downtown.",
            "Jordan asked if anyone wanted to come to his apartment for a movie night on Friday.",
            "Alex complained about his landlord raising rent again and said he might look for a new place too.",
        ],
    },
    {
        "label": "jordan_money",
        "query": "did jordan ask to borrow money",
        "ideal": "Jordan asked to borrow $200 for car repairs, promising to pay it back next month after his paycheck.",
        "near_miss": "Jordan mentioned his car has been making a weird noise and he's worried it might need expensive repairs soon.",
        "echo_distractor": 'Priya replied "omg Jordan asked to borrow money?" after Mike brought it up, clearly surprised.',
        "distractors": [
            "Priya asked if anyone could lend her a charger for the conference since she forgot hers at home.",
            "Mike joked about being broke after buying concert tickets for the whole group.",
            "Sarah said she finally paid off her student loans and celebrated by treating herself to a nice dinner.",
        ],
    },
    {
        "label": "priya_conference",
        "query": "where's priya presenting at",
        "ideal": "Priya is presenting at a conference in Austin the week of the 20th and is nervous about her talk.",
        "near_miss": "Priya mentioned she's been working late all week preparing slides for an upcoming work presentation.",
        "echo_distractor": 'Alex said "wait Priya\'s presenting at a conference? that\'s awesome" when he heard the news secondhand.',
        "distractors": [
            "Jordan talked about wanting to visit Austin sometime for the music scene and good barbecue.",
            "Alex said he's thinking about going to a tech conference in Seattle next quarter.",
            "Mike asked if anyone's been to Austin and has restaurant recommendations for a trip he's planning.",
        ],
    },
    {
        "label": "mike_job_mention",
        "query": "what's going on with mike's job",
        "ideal": "Sarah mentioned that Mike got a new job offer at a startup called Flux, though Mike hasn't said anything about it himself.",
        "near_miss": "Mike complained about his current job being stressful lately and said he's been thinking about a change.",
        "echo_distractor": 'Jordan texted "wait what, Mike has a job thing going on??" after overhearing it from someone else.',
        "distractors": [
            "Sarah talked about her own job search and how frustrating it's been getting rejections.",
            "Priya mentioned her company might be doing layoffs soon and she's anxious about it.",
            "Jordan asked Mike if he wanted to grab lunch sometime next week to catch up.",
        ],
    },
    {
        "label": "jordan_accident",
        "query": "did something happen to jordan",
        "ideal": "Priya mentioned that Jordan got into a minor car accident but is okay, just a bit shaken up.",
        "near_miss": "Jordan said he's been driving a lot more lately for a new part-time delivery gig he picked up.",
        "echo_distractor": 'Sarah reacted with "omg Jordan got in an accident?! is he seeing this" as soon as she heard.',
        "distractors": [
            "Mike talked about a close call he had on the highway last week with a reckless driver.",
            "Sarah asked if everyone was doing okay after the big storm that hit the area.",
            "Alex mentioned his sister got into a minor fender bender but everyone's fine.",
        ],
    },
    {
        "label": "priya_engaged",
        "query": "did priya get engaged",
        "ideal": "Mike mentioned that Priya got engaged over the weekend, though he said he only heard about it secondhand.",
        "near_miss": "Priya mentioned she's been dating someone seriously for a while and things have been going really well.",
        "echo_distractor": 'Jordan texted "WAIT Priya\'s engaged?!" immediately after hearing the news from Mike.',
        "distractors": [
            "Sarah talked about going to a friend's wedding next month and needing to find a dress.",
            "Jordan joked about never wanting to get married and preferring to stay single forever.",
            "Alex mentioned his cousin just got engaged and is already planning a huge wedding.",
        ],
    },
    {
        "label": "jordan_marathon",
        "query": "is jordan training for a race",
        "ideal": "Alex mentioned to the group that Jordan is training for a half marathon in May, even though Jordan hasn't brought it up himself.",
        "near_miss": "Jordan mentioned he's been trying to get back into running after a long break but hasn't set any real goals.",
        "echo_distractor": 'Priya said "since when is Jordan training for a race lol" when Alex brought it up in the group.',
        "distractors": [
            "Mike talked about signing up for a 5k with some coworkers just for fun.",
            "Sarah mentioned she started going to a new gym and has been really into weightlifting lately.",
            "Priya asked if anyone wanted to join a casual running group that meets on weekends.",
        ],
    },
    {
        "label": "alex_seattle",
        "query": "is alex thinking about moving",
        "ideal": "Sarah mentioned that Alex is thinking about moving to Seattle for a new job, though he hasn't announced anything publicly.",
        "near_miss": "Alex mentioned he's been feeling a bit burnt out at his current job and considering a change.",
        "echo_distractor": 'Mike reacted with "hold on, Alex is actually thinking about moving?" after Sarah mentioned it.',
        "distractors": [
            "Jordan talked about wanting to visit Seattle sometime, mostly for the coffee shops.",
            "Mike mentioned his company might be opening a new office on the west coast.",
            "Priya said she's always wanted to live somewhere rainy like the Pacific Northwest.",
        ],
    },
    {
        "label": "weekend_plans",
        "query": "what's everyone doing this weekend",
        "ideal": "The group settled on getting dinner Saturday night at the new ramen place, with Sarah and Mike confirming they'd both make it.",
        "near_miss": "Jordan mentioned he might be busy this weekend helping his brother move into a new place.",
        "echo_distractor": 'Priya texted "omg wait what\'s everyone even doing this weekend" without actually answering it herself.',
        "distractors": [
            "Priya talked about a work deadline she has to hit by Monday and how stressed she is about it.",
            "Alex mentioned he finally finished a video game he'd been playing for weeks.",
            "Mike complained about his internet being down for most of the week.",
        ],
    },
    {
        "label": "flux_startup",
        "query": "what's flux, the startup mike might join",
        "ideal": "Sarah said Flux is a small startup working on some kind of logistics software, and that's the offer Mike reportedly got.",
        "near_miss": "Mike mentioned he's been doing a lot of interviews lately but didn't say which companies.",
        "echo_distractor": 'Jordan said "wait what even is Flux, never heard of it" after Sarah brought up Mike\'s offer.',
        "distractors": [
            "Jordan talked about a startup his friend works at that does something with solar panels.",
            "Alex mentioned he's thinking about starting his own small business on the side.",
            "Priya's company announced a new internal tool rollout that everyone has to learn.",
        ],
    },
    {
        "label": "sarah_couch",
        "query": "does sarah need help with anything for the move",
        "ideal": "Sarah asked for help finding a new couch before her move on March 15th, since her old one won't fit in the new place.",
        "near_miss": "Sarah mentioned she's been slowly packing up her apartment and it's taking longer than expected.",
        "echo_distractor": 'Mike said "does Sarah seriously need help with the move already?" without offering any specifics.',
        "distractors": [
            "Mike offered to help anyone move stuff if they ever needed a hand with a truck.",
            "Jordan talked about redecorating his room and wanting new furniture.",
            "Priya mentioned she's thinking about getting a new couch too, unrelated to Sarah's situation.",
        ],
    },
    {
        "label": "austin_trip",
        "query": "is anyone going to austin soon",
        "ideal": "Priya is headed to Austin the week of the 20th for a work conference where she's presenting.",
        "near_miss": "Jordan mentioned he's always wanted to road trip through Texas sometime, Austin included.",
        "echo_distractor": 'Jordan said "hold on, is someone actually going to Austin soon?" after overhearing part of the conversation.',
        "distractors": [
            "Mike talked about a trip he's planning to Colorado for a ski weekend.",
            "Sarah mentioned she might visit her parents out of state next month.",
            "Alex joked about never having left the state his whole life.",
        ],
    },
    {
        "label": "sarah_couch_color",
        "query": "what color couch is sarah looking for",
        "ideal": "Sarah said she's hoping to find a grey or navy couch for the new apartment, something that won't show stains easily.",
        "near_miss": "Sarah mentioned she's been browsing furniture stores online but hasn't found anything she likes yet.",
        "echo_distractor": 'Priya replied "wait what color couch is she even getting" without actually knowing the answer.',
        "distractors": [
            "Mike mentioned he just repainted his living room a dark green color.",
            "Priya talked about redoing her apartment's color scheme after the conference.",
            "Jordan joked about his roommate's terrible taste in furniture.",
        ],
    },
    {
        "label": "mike_startup_role",
        "query": "what role did mike get offered",
        "ideal": "Sarah said Mike was offered a backend engineering role at Flux, with a start date sometime in April.",
        "near_miss": "Mike mentioned he's been doing a lot of technical interviews lately but hasn't said what positions.",
        "echo_distractor": 'Jordan said "okay but what role did Mike even get offered" without anyone answering him directly.',
        "distractors": [
            "Jordan talked about his part-time delivery gig and how many hours he's been working.",
            "Priya mentioned her team at work just reorganized and she has a new manager now.",
            "Alex complained about his job not giving him a raise despite good reviews.",
        ],
    },
    {
        "label": "jordan_marathon_date",
        "query": "when's jordan's half marathon",
        "ideal": "Alex mentioned Jordan's half marathon is scheduled for sometime in May, though the exact date wasn't confirmed.",
        "near_miss": "Jordan mentioned he's been increasing his weekly mileage as part of some training plan.",
        "echo_distractor": 'Sarah texted "wait when IS Jordan\'s half marathon again" without getting a clear answer in that message.',
        "distractors": [
            "Mike talked about wanting to do a triathlon next year if he can get in shape.",
            "Sarah joked about never running unless something's chasing her.",
            "Priya mentioned her gym is hosting a charity 5k next month.",
        ],
    },
    {
        "label": "priya_fiance",
        "query": "who's priya engaged to",
        "ideal": "Mike mentioned Priya's fiancé is someone she's been dating for almost two years, though he wasn't sure of many details.",
        "near_miss": "Priya mentioned she's been in a relationship for a while but hasn't talked about it much lately.",
        "echo_distractor": 'Sarah texted "WAIT who is Priya even engaged to" right after hearing the news, clearly caught off guard.',
        "distractors": [
            "Sarah talked about setting up a friend on a blind date next weekend.",
            "Jordan joked about being perpetually single and not minding it.",
            "Alex mentioned he's been using a dating app but hasn't had much luck.",
        ],
    },
    {
        "label": "alex_seattle_timeline",
        "query": "when would alex move to seattle",
        "ideal": "Sarah said Alex is hoping to move to Seattle sometime this summer if the new job offer works out.",
        "near_miss": "Alex mentioned he's been feeling restless in his current city and wants a change of scenery.",
        "echo_distractor": 'Priya said "wait when would Alex even move to Seattle" without anyone clarifying in that exchange.',
        "distractors": [
            "Mike talked about visiting Seattle once for a work conference a few years back.",
            "Jordan joked about hating cold, rainy weather and never wanting to live somewhere like that.",
            "Priya mentioned her cousin just moved to Portland for a new job.",
        ],
    },
    {
        "label": "weekend_dinner_place",
        "query": "where's the group getting dinner this weekend",
        "ideal": "The group agreed on trying the new ramen place downtown for dinner Saturday night.",
        "near_miss": "Mike mentioned he's been wanting to try more restaurants downtown lately.",
        "echo_distractor": 'Alex asked "okay but where IS the group getting dinner this weekend" without getting a clear answer yet.',
        "distractors": [
            "Sarah talked about cooking a big dinner at home sometime next week.",
            "Jordan mentioned he's been craving pizza all week.",
            "Priya said she's been too busy with conference prep to think about food plans.",
        ],
    },
    {
        "label": "jordan_car_repair_cost",
        "query": "how much did jordan's car repair cost",
        "ideal": "Jordan said the car repair ended up costing $200, which is why he asked to borrow money to cover it.",
        "near_miss": "Jordan mentioned his car has needed a lot of repairs lately and it's been expensive overall.",
        "echo_distractor": 'Mike said "how much did Jordan\'s car repair even cost, that\'s rough" without stating a number himself.',
        "distractors": [
            "Mike talked about getting a flat tire fixed for cheap at a shop near his place.",
            "Sarah mentioned she's thinking about selling her car since she barely drives it.",
            "Alex joked about his car being held together by duct tape at this point.",
        ],
    },
    {
        "label": "priya_conference_topic",
        "query": "what's priya presenting about at the conference",
        "ideal": "Priya mentioned her conference talk in Austin is about some new data pipeline work her team has been doing.",
        "near_miss": "Priya mentioned she's been nervous about public speaking in general lately.",
        "echo_distractor": 'Jordan asked "wait what\'s Priya even presenting about at that conference" without getting an answer in that message.',
        "distractors": [
            "Mike talked about a work presentation he has coming up next month.",
            "Jordan joked about hating conferences because of all the networking small talk.",
            "Sarah mentioned she went to a conference once and thought it was boring.",
        ],
    },
    {
        "label": "mike_flux_start_date",
        "query": "when does mike start the new job",
        "ideal": "Sarah mentioned Mike's new job at Flux is supposed to start sometime in April, assuming he accepts the offer.",
        "near_miss": "Mike mentioned he's been giving notice soon but didn't specify when exactly.",
        "echo_distractor": 'Priya said "wait when does Mike even start the new job" without anyone confirming a date.',
        "distractors": [
            "Jordan talked about starting a new part-time gig a few weeks ago.",
            "Priya mentioned her internship starts later this summer.",
            "Alex joked about never wanting to start a new job on a Monday.",
        ],
    },
    {
        "label": "sarah_moving_help",
        "query": "who's helping sarah move",
        "ideal": "Mike offered to help Sarah move using his truck on the weekend of March 15th.",
        "near_miss": "Sarah mentioned she's dreading the moving process and hoping it goes smoothly.",
        "echo_distractor": 'Jordan asked "does anyone know who\'s even helping Sarah move" without getting an answer in that exchange.',
        "distractors": [
            "Jordan talked about helping his brother move last month and how exhausting it was.",
            "Priya joked about hiring movers instead of asking friends for help.",
            "Alex mentioned he's never had to move apartments before.",
        ],
    },
    {
        "label": "jordan_accident_location",
        "query": "where did jordan's car accident happen",
        "ideal": "Priya mentioned Jordan's car accident happened near his work, just a minor fender bender in a parking lot.",
        "near_miss": "Jordan mentioned traffic near his work has been really bad lately.",
        "echo_distractor": 'Mike texted "wait where did Jordan\'s accident even happen" without getting a clear answer yet.',
        "distractors": [
            "Mike talked about almost getting into an accident on the highway last week.",
            "Sarah mentioned her commute has gotten longer because of construction.",
            "Alex joked about being a bad driver but never actually getting into trouble.",
        ],
    },
    {
        "label": "alex_seattle_job",
        "query": "what job is alex looking at in seattle",
        "ideal": "Sarah said Alex is looking at a software engineering job at a company in Seattle, though nothing's finalized yet.",
        "near_miss": "Alex mentioned he's been applying to a bunch of jobs lately without much luck.",
        "echo_distractor": 'Sarah said "what job is Alex even looking at in Seattle" without specifying anything concrete.',
        "distractors": [
            "Mike talked about a recruiter reaching out to him about a role he wasn't interested in.",
            "Jordan mentioned he's happy where he currently works and not job hunting.",
            "Priya joked about wanting to quit her job every Monday morning.",
        ],
    },
]
