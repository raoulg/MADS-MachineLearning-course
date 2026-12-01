# Les 4 — Taal en attention

Lees uit *Understanding Deep Learning* hoofdstuk 12, Transformers.

Een kernel ziet buren, een state loopt een as af. Attention is de derde manier om met een
as om te gaan: elke positie kijkt naar alle andere tegelijk. Attention zit in de meeste
architecturen van nu, ook buiten taal, en daarom staat het hier.

Taal brengt een eigen probleem mee. In les 1 gaf een afbeelding één vector per item.
Een lang document past niet in een context window en wordt een matrix `(chunks, dim)`.
Hoe je chunkt, hoe je aanvult met padding en hoe je de chunks weer samenvoegt zijn dan
ontwerpkeuzes.

## De student begrijpt

4.1 Dat tekst via tokens een reeks vectoren wordt, en dat subword-tokenization tussen
woorden en letters in zit. Een tokenizer telt zijn vocabulaire uit tekst: de tekst wordt
opgeschoond, en byte-pair encoding begint bij losse letters en voegt steeds het vaakst
voorkomende paar samen, dus de vocabulaire volgt de tekst waarop hij gebouwd is. Het
context window is een maximum aantal tokens; hoeveel tekst daarin past hangt af van de
tokenizer.

4.2 Wat attention met een as doet: elke positie krijgt een nieuwe vector, een gewogen som
van alle posities. Het gewicht hangt af van hoe relevant de andere positie is, niet van
hoe ver weg ze staat. De shape `(B, L, D)` blijft gelijk.

4.3 Hoe attention zich verhoudt tot een kernel en een state: een kernel ziet alleen buren,
een state neemt context stap voor stap mee, attention ziet alle posities in één keer.
Attention kent daardoor geen volgorde; positional encoding voegt de positie toe aan elke
vector.

4.4 Waarom attention in bijna elke architectuur zit: elke positie bereikt elke andere in
één stap, en alle posities worden parallel berekend. Wat het kost: elke positie krijgt een
gewicht naar elke andere, dus rekenwerk en geheugen groeien met het kwadraat van de
lengte. Het aantal parameters hangt niet van de lengte af.

4.5 Wat een mask doet: posities die niet mogen meetellen krijgen gewicht nul. Een padding
mask zet de padding op nul. Een causal mask laat elke positie alleen de posities ervoor
zien. Dat is het verschil tussen een encoder, die de hele tekst in één keer leest, en een
decoder, die steeds het volgende token voorspelt.

4.6 Wat multi-head attention is: meerdere gewogen sommen naast elkaar, elk met eigen
parameters, zodat elke head op iets anders kan letten.

4.7 Hoe je met tekst zoekt: retrieve and rerank. Je embedt alle teksten één keer, elk
apart, en bewaart de vectoren. Een vraag wordt ook een vector, en de cosine distance haalt
de teksten op die er het dichtst bij liggen. Daarna leest een reranker de vraag en elke
opgehaalde tekst samen in één context window, zodat attention over beide loopt, en zet de
beste bovenaan. De reranker is nauwkeuriger, maar kost een pass per paar; daarom krijgt hij
alleen de top.

4.8 Wat je doet als een document niet in het context window past: chunken en elke chunk
embedden. Dat geeft per document een matrix `(chunks, dim)`. Kleinere chunks geven meer
chunks om op te slaan en samen te voegen; meer overlap laat de encoder meer tokens lezen.
Ook een groter context window maakt chunken niet overbodig, want attention kost
kwadratisch in de lengte (4.4).

4.9 Waarom padding de aggregatie verstoort: documenten hebben een verschillend aantal
chunks, dus in een batch vul je korte documenten aan met nulvectoren. Een gewoon
gemiddelde telt die nullen mee en trekt korte documenten naar de oorsprong; een masked
mean middelt alleen over de echte chunks.

## De student kan

4.10 Een lang document terugbrengen tot één vector: chunken, embedden via een cache,
aanvullen met padding en masked aggregeren. De soort aggregatie en het aantal chunks dat
je gebruikt zijn hyperparameters.

4.11 Twee stromen fuseren, zoals een zelf ontworpen feature naast een geleerde embedding.
Een tweede stroom voegt alleen iets toe als hij informatie draagt die de eerste stroom
niet heeft; wat een stroom bijdraagt, zie je aan hetzelfde model zonder die stroom.

4.12 Waar attention in een ontwerp iets oplevert: binnen een chunk doet de encoder het
al, over de chunks heen voegt het parameters toe die met weinig voorbeelden per klasse
geleerd moeten worden. Waar het zit, is een keuze in het ontwerp, net als de aggregatie.

## Materiaal

| leerdoel | onderwerp | notebook |
|---|---|---|
| 4.1 | tokens, byte-pair encoding, het context window | `01_tokenization` |
| 4.2, 4.3, 4.4, 4.5, 4.6 | attention, positional encoding, padding en causal mask, multi-head | `02_attention` |
| 4.8, 4.9, 4.10 | lange documenten, padding, masked aggregatie, hyperparameters | `03_long_documents` |
| 4.7 | retrieve and rerank | `04_retrieval` |
| 4.11 | fusie, en het model zonder één stroom | `05_composition` |
| 4.12 | waar attention iets oplevert | les |

Publiceren naar de klas en voortbouwen op het werk van anderen (1.15, 2.12) geldt in elke
les en staat hier niet opnieuw.

Generatieve modellen zitten niet in deze les. Les 4 gaat over de representatie van taal;
een generalist gebruiken in plaats van zelf trainen is les 7.

## Resources

- Transformers & attention 1: https://www.youtube.com/watch?v=yGTUuEx3GkA
- Transformers & attention 2: https://www.youtube.com/watch?v=tIvKXrEDMhk
- Optioneel — Attention is all you need: https://arxiv.org/pdf/1706.03762.pdf
- Optioneel — Transformer explainer: https://poloclub.github.io/transformer-explainer/
