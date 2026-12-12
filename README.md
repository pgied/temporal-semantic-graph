# The Temporal-Semantic Graph: Topological Modeling of Narrative Evolution in Political Discourse

Code accompanying the paper by Patrick Giedemann¹, Pius von Däniken¹, Raquel Rodríguez-García²,
Mark Cieliebak¹, Gerold Schneider³, and Jan Milan Deriu¹, accepted to _Transactions of the
Association for Computational Linguistics_ (TACL). The preprint is on
[arXiv](https://arxiv.org/abs/2612.01877).

¹ Centre for Artificial Intelligence, ZHAW School of Engineering, Winterthur, Switzerland\
² NLP & IR Group, Universidad Nacional de Educación a Distancia (UNED), Madrid, Spain\
³ Department of Computational Linguistics, University of Zurich, Switzerland

Explore the graph and our annotations in the
**[interactive demo](https://pgied.github.io/temporal-semantic-graph-explorer/)**, described
under [Demo](#demo).

The pipeline turns a collection of time-stamped documents into a graph that shows how
topics develop over time. We apply it to 39,284 tweets by US senators from June 2017 to
January 2023 (115th–117th Congress), which we also annotated (see [Annotations](#annotations)).

The tweets were released with _Natural Language Decompositions of Implicit Content Enable
Better Text Representations_ (Hoyle et al., 2023), whose authors also used GPT-3.5 to
generate **decompositions** of every tweet: short statements that spell out what it says
and implies. For example, the tweet

> While severe weather remains a threat over the next couple of days, it's imperative that you're prepared. More info

is decomposed into five statements:

- Severe weather is predicted in the coming days
- Preparing for severe weather is necessary
- People should take necessary precautions before severe weather hits
- Staying informed about the weather is important
- Being prepared can reduce damage caused by severe weather

Tweets and decompositions are not part of this repository; download them from the authors'
repository as described in [Dataset](#dataset).

With the data in place, the pipeline has two stages, each a separate command:

```
tweets + decompositions ──encode──▶ embeddings ──map──▶ temporal Mapper graph
```

1. **encode**: embed the decompositions of every tweet with a sentence-transformers model.
   Embedding the decompositions instead of the raw tweets captures what a tweet implies,
   not only its wording.
2. **map**: build the graph with Mapper, using time as the lens. The time axis is covered
   with overlapping windows and the tweets in each window are clustered (HDBSCAN on the
   embeddings). Each cluster becomes a node, and clusters that share tweets are connected.
   The graph is written twice: nodes and edges only, and extended with the time window,
   tweets and topics of every node.

## Setup

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/pgied/temporal-semantic-graph.git
cd temporal-semantic-graph
uv sync                      # creates .venv and installs the locked dependencies
```

The first `encode` run downloads the embedding model
([infgrad/Jasper-Token-Compression-600M](https://huggingface.co/infgrad/Jasper-Token-Compression-600M))
from the Hugging Face Hub. A GPU is recommended for this stage.

## Dataset

You need two files from <https://github.com/ahoho/inferential-decompositions/tree/main/data>:

| File                                  | Content                                                                                                                                                |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sampled_tweets_senate_115-117.jsonl` | Tweets by US senators (115th–117th Congress), one JSON object per line: `id`, `datetime`, `tweet`, `party`, `bioguide`, `account_type`, `topic_idx`, … |
| `gpt3.5_tweets_to_gen_all.jsonl`      | Line _i_ holds the GPT-3.5 "inferential decompositions" of the tweet on line _i_ of the file above (a JSON list of short statements).                  |

### 1. Download the files into `data/raw/`

**Browser:** open the link above, open each of the two files, click _Download raw file_
and save it in `data/raw/`.

**Command line** (in Windows PowerShell, type `curl.exe` instead of `curl`):

```bash
curl -L -o data/raw/sampled_tweets_senate_115-117.jsonl https://raw.githubusercontent.com/ahoho/inferential-decompositions/main/data/sampled_tweets_senate_115-117.jsonl
curl -L -o data/raw/gpt3.5_tweets_to_gen_all.jsonl https://raw.githubusercontent.com/ahoho/inferential-decompositions/main/data/gpt3.5_tweets_to_gen_all.jsonl
```

Each file has 39,284 lines.

### 2. Check the paths in `conf/data/senate.yaml`

If you saved the files somewhere else, change the paths there. Absolute paths and paths
relative to the project root both work:

```yaml
tweets_path: data/raw/sampled_tweets_senate_115-117.jsonl
decompositions_path: data/raw/gpt3.5_tweets_to_gen_all.jsonl
```

### Time convention

`datetime` is kept in UTC. `created_at_day` is the calendar day in US Eastern time
(the time zone of the raw timestamps), as in the annotations.

## Annotations

Every one of the 39,284 tweets is labelled with its **setting** (policy domain), its
**characters** (hero, villain, victim) and the **moral foundations** it appeals to (Moral
Foundations Theory, MFT). The labels were produced by large language models and checked
against labels by crowdworkers (see [How the labels were made](#how-the-labels-were-made)).
They are part of this repository, in [`data/annotations/final/`](data/annotations/final/):

| File                                                                      | Content                                                                                                                                                                   |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `df_annotations_resolution_0.8.csv` … `df_annotations_resolution_1.2.csv` | One row per tweet: the tweet `id` and the labels below. The five files differ only in `community_id_y`, the senator communities at resolution 0.8, 0.9, 1.0, 1.1 and 1.2. |

The files are joined with the downloaded dataset by `id`. `load_annotations_df` returns the full
table (tweet, metadata, decompositions, `created_at_day` and all labels), in the order of the
annotation file:

```python
from src.data.loader import load_annotations_df

df = load_annotations_df(
    "data/annotations/final/df_annotations_resolution_1.0.csv",
    "data/raw/sampled_tweets_senate_115-117.jsonl",
    "data/raw/gpt3.5_tweets_to_gen_all.jsonl",
)
```

### Setting

`cap_setting` (code) and `cap_setting_label` (name): the policy domain of the tweet, one of
the major topics of the Comparative Agendas Project (CAP) as defined in the
[CAP master codebook](https://www.comparativeagendas.net/pages/master-codebook) (Bevan, 2019).
The names are those of the codebook, but `cap_setting` numbers the topics without gaps, so
from Law and Crime on it differs from the codebook's codes (column _CAP_). Every tweet has
exactly one setting; the 1,221 tweets without a CAP topic have `99` (Other).

| Code | Setting               | CAP |
| ---- | --------------------- | --- |
| 1    | Macroeconomics        | 1   |
| 2    | Civil Rights          | 2   |
| 3    | Health                | 3   |
| 4    | Agriculture           | 4   |
| 5    | Labor                 | 5   |
| 6    | Education             | 6   |
| 7    | Environment           | 7   |
| 8    | Energy                | 8   |
| 9    | Immigration           | 9   |
| 10   | Transportation        | 10  |
| 11   | Law and Crime         | 12  |
| 12   | Social Welfare        | 13  |
| 13   | Housing               | 14  |
| 14   | Domestic Commerce     | 15  |
| 15   | Defense               | 16  |
| 16   | Technology            | 17  |
| 17   | Foreign Trade         | 18  |
| 18   | International Affairs | 19  |
| 19   | Government Operations | 20  |
| 20   | Public Lands          | 21  |
| 21   | Culture               | 23  |
| 99   | Other                 | -   |

**Reference:** Bevan, S. (2019). Gone fishing: The creation of the Comparative Agendas Project
master codebook. In F. R. Baumgartner, C. Breunig & E. Grossman (Eds.), _Comparative Policy
Agendas: Theory, Tools, Data_ (pp. 17–34). Oxford University Press.
<https://doi.org/10.1093/oso/9780198835332.003.0002>

### Characters

The actors the tweet casts in the three character roles of the Narrative Policy Framework
(NPF; Jones & McBeth, 2010; Shanahan et al., 2018). A column is empty if the tweet has no
character in that role.

| Column    | Role                                                                                                                                |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `hero`    | who acts to solve the problem or is praised                                                                                         |
| `villain` | who causes the problem or is blamed                                                                                                 |
| `victim`  | who suffers from the problem                                                                                                        |
| `focus`   | the role the tweet centres on: `Hero`, `Villain` or `Victim`. Always one of the filled roles; empty if the tweet has no characters. |

`hero`, `villain` and `victim` take one of these categories:

| Category                 | Actor                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| `Author_Themselves`      | the senator who posted the tweet                                                          |
| `Author_InGroup`         | a group the author belongs to or speaks for ("we": their state, the US and its allies, …) |
| `Civilians_General`      | the public, citizens in general                                                           |
| `Civilians_Identity`     | people defined by a shared identity or situation (e.g. minority voters, asylum seekers)   |
| `Congress`               | Congress                                                                                  |
| `Government_Institution` | government agencies and departments (e.g. EPA, VA, FCC)                                   |
| `Judicial_Institution`   | courts                                                                                    |
| `Law_Enforcement`        | police and other law enforcement                                                          |
| `Military`               | the armed forces                                                                          |
| `President Trump`        | Donald Trump, in tweets from his presidency                                               |
| `President Biden`        | Joe Biden, in tweets from his presidency                                                  |
| `Republican_General`     | the Republican Party or Republicans as a group                                            |
| `Democrat_General`       | the Democratic Party or Democrats as a group                                              |
| `Republican_Specific`    | a named Republican                                                                        |
| `Democrat_Specific`      | a named Democrat                                                                          |
| `Politician_Specific`    | a named politician or public figure                                                       |
| `Private_Sector`         | companies and industries                                                                  |
| `NGO_Activist`           | NGOs, activists and advocacy groups                                                       |
| `Media_General`          | the media in general                                                                      |
| `Media_Specific`         | a named media outlet or journalist                                                        |
| `Foreign_State`          | a foreign country or government                                                           |
| `Foreign_Organization`   | an international organisation (e.g. UN, EU, NATO)                                         |
| `NonState_Violent`       | criminals and violent non-state actors (e.g. traffickers, cybercriminals)                 |
| `Abstract_Entity`        | something that is not a person or group (e.g. a law, a trade agreement, a lake)           |

**References:**

- Jones, M. D., & McBeth, M. K. (2010). A Narrative Policy Framework: Clear enough to be
  wrong? _Policy Studies Journal_, 38(2), 329–353.
  <https://doi.org/10.1111/j.1541-0072.2010.00364.x>
- Shanahan, E. A., Jones, M. D., & McBeth, M. K. (2018). How to conduct a Narrative Policy
  Framework study. _The Social Science Journal_, 55(3), 332–345.
  <https://doi.org/10.1016/j.soscij.2017.12.002>

### Moral foundations (MFT)

Moral Foundations Theory (Graham et al., 2013) describes five foundations of moral
reasoning, each with a virtue and a vice. Each of the ten columns is `1` if the tweet
appeals to that virtue or vice and `0` otherwise; a tweet can appeal to several.

| Foundation        | Virtue      | Vice          | Concern                                                                    |
| ----------------- | ----------- | ------------- | -------------------------------------------------------------------------- |
| Care              | `care`      | `harm`        | protecting others from suffering, or harming them                          |
| Fairness          | `fairness`  | `cheating`    | justice and equal treatment, or cheating and exploitation                  |
| Loyalty           | `loyalty`   | `betrayal`    | standing by one's group or country, or betraying it                        |
| Authority         | `authority` | `subversion`  | respect for legitimate authority, order and tradition, or undermining them |
| Purity (sanctity) | `purity`    | `degradation` | sanctity and the sacred, or degrading and contaminating it                 |

**Reference:** Graham, J., Haidt, J., Koleva, S., Motyl, M., Iyer, R., Wojcik, S. P., &
Ditto, P. H. (2013). Moral Foundations Theory: The pragmatic validity of moral pluralism.
_Advances in Experimental Social Psychology_, 47, 55–130.
<https://doi.org/10.1016/B978-0-12-407236-7.00002-4>

### Other columns

| Column           | Content                                                                                                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------- |
| `senator_name`   | name of the senator                                                                                        |
| `nominate_dim1`  | the senator's DW-NOMINATE score (first dimension): negative is liberal, positive is conservative           |
| `president`      | the president in office when the tweet was posted: `Trump`, or `Biden` from noon ET on 20 January 2021     |
| `community_id_x` | community of the senator at resolution 1.2, the same in all five files                                     |
| `community_id_y` | community of the senator at the resolution in the file name (2 communities at 0.8 up to 6 at 1.2)          |
| `component_id`   | connected component of the tweet in the paper's Mapper graph (see below); empty if the tweet is in no node |

`component_id` and the senator communities refer to the Mapper graph of the paper (14,438 nodes,
9,591 edges and 5,015 connected components). Components are numbered by size, starting with 0 for
the component with the most nodes; components of the same size are in no particular order. A
graph you build with this code can differ slightly, see [Reproducibility](#reproducibility).

The senator communities come from a graph of the 120 senators in which two senators are linked
by the Jaccard similarity of the sets of Mapper nodes that contain their tweets. The graph is
partitioned with the Leiden algorithm (Traag et al., 2019) at the resolution in the file name;
a higher resolution gives more and smaller communities. `community_id_x` repeats
`community_id_y` of the 1.2 file. At 1.2, one of the six communities consists of only two
senators, Joseph Manchin and Lisa Murkowski.

**Reference:** Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden:
guaranteeing well-connected communities. _Scientific Reports_, 9, 5233.
<https://doi.org/10.1038/s41598-019-41695-z>

### How the labels were made

Large language models (LLMs) labelled all 39,284 tweets. To choose the model for each
dimension and to measure its quality, we compared the LLMs with crowdworkers on a sample:

1. **Crowd labels.** We sampled 250 tweets, stratified by party and balanced across the
   predefined topics of the dataset and the three Congresses. Workers on Amazon Mechanical
   Turk from English-speaking countries (US, UK, Canada and Australia), paid at a target rate
   of 20 USD per hour, labelled them with the templates in
   [`data/annotations/templates/`](data/annotations/templates/):
   - **Setting:** three workers per tweet (two for three of the tweets).
   - **Characters,** in two steps. First, three workers per tweet said whether the tweet has a
     hero, a villain and a victim. Then the 196 tweets with at least one of these roles by
     majority vote went to five workers each, who named the actor of every present role and
     the role in focus.
   - **Moral foundations:** one batch per foundation, with five labels per tweet from three to
     five workers, collected in two rounds of three and two labels. If a worker labelled a
     tweet in both rounds, the later label counts.
2. **Gold labels.** The crowd labels were aggregated with MACE (Hovy et al., 2013). For the
   moral foundations, MACE ran in two passes: the first removed the workers whose trust score
   (MACE competence, averaged over the virtue and the vice) was below 0.20, and the second
   left out the labels that workers had marked as low confidence and ran MACE again on the
   remaining labels of the trusted workers.
3. **LLM labels.** Grok (`grok-4-1-fast-reasoning`) and Gemini
   (`gemini-3.1-flash-lite-preview`) labelled the same tweets. For the setting and the moral
   foundations, the models saw each tweet together with its decompositions and its date. For
   each dimension, the model that agreed more with the gold labels labelled the whole corpus:
   Grok the characters, Gemini the setting and the moral foundations.

| Dimension                           | Human α | MV agreement | LLM F1 | LLM α  | Tweets |
| ----------------------------------- | ------- | ------------ | ------ | ------ | ------ |
| Setting (Gemini)                    | 0.580   | 0.786        | 0.688  | 0.741  | 250    |
| Characters, overall (Grok)          | 0.537   | 0.800        | 0.614  | 0.617  |        |
| Moral foundations, overall (Gemini) | 0.400   | 0.852        | 0.685  | 0.371  |        |
| _Characters (Grok)_                 |         |              |        |        |        |
| Hero (presence)                     | 0.621   | 0.905        | 0.862  | 0.736  | 250    |
| Villain (presence)                  | 0.649   | 0.921        | 0.819  | 0.705  | 250    |
| Victim (presence)                   | 0.557   | 0.895        | 0.793  | 0.608  | 250    |
| Hero (actor)                        | 0.468   | 0.760        | 0.493  | 0.533  | 106    |
| Villain (actor)                     | 0.519   | 0.742        | 0.684  | 0.742  | 79     |
| Victim (actor)                      | 0.382   | 0.780        | 0.467  | 0.449  | 93     |
| Focus                               | 0.778   | 0.917        | 0.813  | 0.742  | 175    |
| _Moral foundations (Gemini)_        |         |              |        |        |        |
| Care                                | 0.396   | 0.827        | 0.762  | 0.526  | 250    |
| Harm                                | 0.440   | 0.839        | 0.704  | 0.409  | 250    |
| Fairness                            | 0.352   | 0.814        | 0.749  | 0.500  | 250    |
| Cheating                            | 0.540   | 0.879        | 0.806  | 0.612  | 250    |
| Loyalty                             | 0.520   | 0.867        | 0.774  | 0.549  | 250    |
| Betrayal                            | 0.584   | 0.906        | 0.607  | 0.216  | 250    |
| Authority                           | 0.521   | 0.864        | 0.710  | 0.421  | 250    |
| Subversion                          | 0.555   | 0.886        | 0.729  | 0.460  | 250    |
| Purity (sanctity)                   | 0.056   | 0.813        | 0.570  | 0.142  | 249    |
| Degradation                         | 0.038   | 0.826        | 0.438  | -0.122 | 249    |

- **Human α:** Krippendorff's α among the crowdworkers.
- **MV agreement:** the share of workers who chose the majority label, averaged over the
  tweets.
- **LLM F1:** F1 of the LLM against the gold labels. For the setting, the actors and the
  focus, the F1 is averaged over the labels of the gold standard (macro F1); for presence, it
  is the F1 of "Yes" (the role is present); for each virtue and vice, it is averaged over `1`
  and `0`.
- **LLM α:** Krippendorff's α between the LLM and the gold labels.
- **Tweets:** the sample tweets with both a gold label and an LLM label, on which the LLM
  scores are computed.

The overall rows are the unweighted means of the actor and focus rows (characters) and of the
ten moral rows (moral foundations). In all actor scores, `Author_Themselves` and
`Author_InGroup` count as one label. The moral scores use the labels left after the second
MACE pass.

The actor rows have fewer than 250 tweets because a role has an actor only in tweets with
that role: by the majority vote of the first step, 119 tweets have a hero, 83 a villain and
100 a victim, and all 196 tweets of the second step have a focus. Grok, too, named actors only
in tweets in which it had found a role; the 21 of the 196 tweets in which Grok found no role
have no Grok actors and are left out. Purity and degradation have 249 tweets because one tweet
keeps no label after the second MACE pass: one of its three workers was removed in the first
pass, and the other two marked low confidence.

Purity (sanctity) and degradation are so rare in the tweets that the crowdworkers hardly
agreed on them. The paper leaves them out of its analysis, and we recommend using these two
columns with care. The plot, the fourth element of a narrative in the NPF, is not annotated:
we found no guidelines on which the crowdworkers agreed well enough.

To compute the table from the files below, run `uv run python -m src.agreement` (see
[Usage](#usage)). The files are in [`data/annotations/agreement/`](data/annotations/agreement/),
one folder per dimension, with the crowd labels in `human/` and the LLM labels in `gemini/` or
`grok/`. They contain no tweet texts, and the workers are pseudonymised (`W001`, `W002`, …).

| File                                                       | Content                                                                                                                                                                                      |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `setting/human/cap_batch_250_raw_annotations.csv`          | the crowd labels, one row per tweet and worker: `cap_topic`, `secondary_topic` and `confidence`                                                                                              |
| `setting/human/cap_batch_250_agg.csv`                      | the aggregated crowd labels of the 250 tweets                                                                                                                                                |
| `setting/gemini/setting_annotations.json`                  | Gemini's setting for the 500 tweets of `sample.csv`, which include the 250 above, by tweet id: `runs` holds the code of each run, numbered like `cap_setting`                                |
| `setting/gemini/sample.csv`                                | the 500 tweets given to Gemini                                                                                                                                                               |
| `character/human/hvv_binary_batch_250_raw_annotations.csv` | step 1, one row per tweet and worker: `hero_present`, `villain_present` and `victim_present` (`Yes` or `No`) and `confidence`                                                                |
| `character/human/hvv_binary_batch_250_agg.csv`             | step 1, the aggregated crowd labels of the 250 tweets                                                                                                                                        |
| `character/human/hvv_phase2_250_raw_annotations.csv`       | step 2, one row per tweet and worker: the roles shown as present (`*_present`), the actor in `hero`, `villain` and `victim` (empty for a role that is not present), `focus` and `confidence` |
| `character/human/hvv_phase2_250_agg.csv`                   | step 2, the aggregated crowd labels of the 196 tweets                                                                                                                                        |
| `character/grok/grok_hvv_full_phase1_predictions.csv`      | Grok's presence labels for all 39,284 tweets                                                                                                                                                 |
| `character/grok/grok_hvv_full_phase3_predictions.csv`      | Grok's actors and focus for the 28,978 tweets in which it found a role (`None` for a role it found absent)                                                                                   |
| `moral/human/moral_*_250.csv`                              | one file per foundation, one row per label: `round` (1 or 2), `worker`, the virtue and the vice (`1` or `0`), `neither` and `confidence`                                                     |
| `moral/human/moral_*_250_R2.csv`                           | the aggregated labels after the second MACE pass                                                                                                                                             |
| `moral/gemini/moral_annotations_holistic.json`             | Gemini's ten moral labels for 501 tweets, which include the 250 above, by tweet id: `runs` holds the labels of each run                                                                      |

The aggregated files have, per tweet and label, the majority vote (`mv_*`, with the share of
workers who chose it, `*_agreement`, and whether all of them did, `*_unanimous`), Dawid–Skene
(`ds_*`) and MACE (`mace_*`, the gold label), each with a confidence. `src.agreement`
recomputes the gold labels from the raw files; they are the same as the `mace_*` columns.

**Reference:** Hovy, D., Berg-Kirkpatrick, T., Vaswani, A., & Hovy, E. (2013). Learning whom to
trust with MACE. In _Proceedings of the 2013 Conference of the North American Chapter of the
Association for Computational Linguistics: Human Language Technologies_ (pp. 1120–1130).
Association for Computational Linguistics. <https://aclanthology.org/N13-1132/>

## Usage

Run the stages in order. Each stage reads the output of the previous one.

```bash
uv run python -m src.encoder
uv run python -m src.mapper
```

The agreement table of the annotations (see [How the labels were made](#how-the-labels-were-made))
comes from a separate command. It needs only the files in `data/annotations/agreement/`, not
the dataset:

```bash
uv run python -m src.agreement
```

The settings are [Hydra](https://hydra.cc) configs in `conf/` (`data/`, `encoder/`, `mapper/`,
`agreement/`). Any value can be overridden on the command line, for example:

```bash
uv run python -m src.mapper mapper.cover.proximity_cubical_cover.n_intervals=400
uv run python -m src.agreement agreement.character.missing_predictions=none
```

In VS Code, the launch configurations _Encode Documents_, _Map to Graph_ and _Compute
Agreement_ run the three commands.

| Output                                                                                                                                                                   | Written by  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------- |
| `data/embeddings/decomposition/`: parquet dataset, one folder per `created_at_day`; every tweet with its metadata and `embedding`                                        | `encode`    |
| `data/mapper/decomposition/mapper_graph.json`: the Mapper graph, nodes and edges only                                                                                    | `map`       |
| `data/mapper/decomposition/mapper_graph_extended.json`: the same graph with node information                                                                             | `map`       |
| `data/agreement/agreement_table.csv`: the agreement table, one row per dimension: `human_alpha`, `mv_agreement`, `llm_f1`, `llm_alpha` and the number of tweets, `items` | `agreement` |

### The Mapper graph

Both files contain the same graph, with `nodes` (listed in time order) and `edges`
(`[source, target]` pairs of nodes that share tweets; the source lies in the earlier time
window, so edges point forward in time).

In `mapper_graph.json`, every node is just the list of its tweet ids, sorted by time:

```json
{"nodes": {"0": ["877516640719695873", "877557606486769664"], ...}, "edges": [[1, 21], ...]}
```

In `mapper_graph_extended.json`, every node has (times in ISO 8601, UTC):

| Field       | Content                                                                                                                                                                           |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ids`       | the tweet ids, as in `mapper_graph.json`                                                                                                                                          |
| `time_span` | start and end of the time window the node was clustered in                                                                                                                        |
| `items`     | per tweet the fields set in `node_items` of `conf/mapper/default.yaml` (by default `id`, `datetime`, `decomposition`, `message`, `user_id`, `account_type`, `party`, `topic_idx`) |
| `topics`    | per `topic_idx`: `count` in the node, `total_in_time_range` (tweets in the node's time window) and `overall` (all tweets)                                                         |

### Reproducibility

The embedding model runs in bfloat16 on the GPU, which is not reproducible bit for bit across
machines and library versions. Embeddings computed again differ from those of the paper in the
last digits (cosine similarity above 0.999), and with HDBSCAN at `min_cluster_size: 2` this
changes a small part of the graph: a rerun gave 14,427 nodes and 5,036 components instead of the
paper's 14,438 and 5,015. The `map` stage itself reproduces the paper's graph exactly when it is
given the paper's embeddings. Because components are numbered by size, a rebuilt graph can number
them differently from `component_id` in the annotations, so match components by their tweets,
not by their number.

### The agreement table

`conf/agreement/default.yaml` lists the input files and sets how the scores are computed. The
defaults give the table in [How the labels were made](#how-the-labels-were-made):

| Option                          | Default                                          | Meaning                                                                                                            |
| ------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `mace`                          | `max_iter: 50`, `tol: 1.0e-5`, `smoothing: 0.01` | iterations, convergence tolerance and smoothing of MACE                                                            |
| `moral.trust_threshold`         | `0.2`                                            | first MACE pass: remove the workers whose trust score, averaged over the virtue and the vice, is lower             |
| `moral.min_confidence`          | `medium`                                         | second MACE pass: leave out the labels below this confidence (`low` < `medium` < `high`)                           |
| `character.merge_author_labels` | `true`                                           | count `Author_Themselves` and `Author_InGroup` as one label in the actor rows                                      |
| `character.presence_f1`         | `positive`                                       | presence rows: F1 of "Yes" (`positive`) or averaged over "Yes" and "No" (`macro`)                                  |
| `character.missing_predictions` | `skip`                                           | actor rows, tweets in which Grok found no role: leave them out (`skip`) or count them as the label "None" (`none`) |

The command prints the table and, for each moral batch, the workers removed in the first MACE
pass.

## Project structure

```
temporal-semantic-graph/
├── conf/                       # Hydra configs
│   ├── conf.yaml               # defaults: which data, encoder, mapper and agreement config
│   ├── data/senate.yaml        # paths of the downloaded dataset
│   ├── encoder/decomposition.yaml
│   ├── mapper/default.yaml     # lens, cover, clusterer, node fields
│   └── agreement/default.yaml  # input files and options of the agreement table
├── src/
│   ├── encoder.py              # stage 1 entry point
│   ├── mapper.py               # stage 2 entry point
│   ├── agreement.py            # entry point of the agreement table
│   ├── data/loader.py          # loads the dataset and joins the annotations
│   ├── encoders/               # decomposition_encoder: tweets -> embeddings
│   ├── mappers/                # mapper_graph: embeddings -> simple and extended graph JSON
│   │                           # temporal_mapper: Mapper that keeps the time window of every node
│   ├── agreements/             # aggregation: majority vote, MACE; metrics: Krippendorff's α, F1
│   │                           # agreement_table: crowd and LLM labels -> agreement table
│   └── utils/
├── data/
│   ├── raw/                    # put the downloaded dataset files here (git-ignored)
│   ├── annotations/
│   │   ├── final/              # our annotations: setting, characters, moral foundations
│   │   ├── agreement/          # crowd and LLM labels of the 250-tweet sample, per dimension
│   │   └── templates/          # the Mechanical Turk templates the crowdworkers used
│   ├── embeddings/             # stage 1 output (git-ignored)
│   ├── mapper/                 # stage 2 output (git-ignored)
│   └── agreement/              # agreement table (git-ignored)
├── pyproject.toml
└── uv.lock
```

## Demo

The graph can be explored in an interactive web app:
**[open the demo](https://pgied.github.io/temporal-semantic-graph-explorer/)**.
The app shows the graph built with this code from the senator tweets, together with our
annotations.

- **Timeline:** every connected component of the graph, which the app calls a topic, is a
  band from where it arises to where it ends. Play the timeline forward, or search the
  topics by keyword.
- **Colors:** nodes are colored by the party balance of their tweets, or by the share of
  tweets with an annotation you choose: a setting, a character, a moral foundation, a
  senator or a senator community.
- **Side panel:** click a topic or a node to see its activity over time, party split,
  senator communities, annotations, senators and tweets.
- **Links:** the address holds the current view and selection, so any view can be shared.

## Citation

If you use this code or the annotations, please cite our paper. It has been accepted to TACL;
until it is published there, please cite the arXiv preprint:
<!-- TODO: replace with the TACL reference once the paper is published -->

```bibtex
@misc{giedemann2026temporalsemanticgraphtopologicalmodeling,
      title={The Temporal-Semantic Graph: Topological Modeling of Narrative Evolution in Political Discourse}, 
      author={Patrick Giedemann and Pius von Däniken and Raquel Rodríguez-García and Mark Cieliebak and Gerold Schneider and Jan Milan Deriu},
      year={2026},
      eprint={2612.01877},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.01877}, 
}
```

If you use the tweets or decompositions, please also cite the paper they come from:

```bibtex
@inproceedings{hoyle-etal-2023-natural,
  title     = {Natural Language Decompositions of Implicit Content Enable Better Text Representations},
  author    = {Hoyle, Alexander and Sarkar, Rupak and Goel, Pranav and Resnik, Philip},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  year      = {2023},
  pages     = {13188--13214},
  doi       = {10.18653/v1/2023.emnlp-main.815},
}
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The license does not
cover the dataset.
