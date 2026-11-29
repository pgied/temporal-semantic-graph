# temporal-semantic-graph

Code accompanying the paper **_<Paper title>_** (<authors>, <venue> <year>). <!-- TODO: fill in -->

The pipeline turns a collection of time-stamped documents into a graph that shows how
topics develop over time. It has three stages, each a separate command:

```
tweets + decompositions ──encode──▶ embeddings ──map──▶ temporal Mapper graph
```

1. **encode**: embed the decompositions of every tweet with a sentence-transformers model.
2. **map**: build the graph with Mapper, using time as the lens. The time axis is covered
   with overlapping windows and the tweets in each window are clustered (HDBSCAN on the
   embeddings). Each cluster becomes a node, and clusters that share tweets are connected.
   The graph is written twice: nodes and edges only, and extended with the time window,
   tweets and topics of every node.

## Setup

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this-repository>
cd temporal-semantic-graph
uv sync                      # creates .venv and installs the locked dependencies
```

The first `encode` run downloads the embedding model
([infgrad/Jasper-Token-Compression-600M](https://huggingface.co/infgrad/Jasper-Token-Compression-600M))
from the Hugging Face Hub. A GPU is recommended for this stage.

## Dataset

The tweets and their decompositions come from Hoyle et al. (2023), _Natural Language
Decompositions of Implicit Content Enable Better Text Representations_ (EMNLP 2023).
Get them from <https://github.com/ahoho/inferential-decompositions/tree/main/data>:

| File | Content |
| --- | --- |
| `sampled_tweets_senate_115-117.jsonl` | Tweets by US senators (115th–117th Congress), one JSON object per line: `id`, `datetime`, `tweet`, `party`, `bioguide`, `account_type`, `topic_idx`, … |
| `gpt3.5_tweets_to_gen_all.jsonl` | Line _i_ holds the GPT-3.5 "inferential decompositions" of the tweet on line _i_ of the file above (a JSON list of short statements). |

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

Our annotations extend the senator dataset of Hoyle et al. (2023). Every one of the 39,284
tweets is labelled with its **setting** (policy domain), its **characters** (hero, villain,
victim) and the **moral foundations** it appeals to (Moral Foundations Theory, MFT).
The annotations are part of this repository, in [`data/annotations/`](data/annotations/):

| File | Content |
| --- | --- |
| `df_annotations_resolution_0.8.csv` … `df_annotations_resolution_1.2.csv` | One row per tweet: the tweet `id` and the labels below. The five files differ only in `community_id_y`, the senator communities at resolution 0.8, 0.9, 1.0, 1.1 and 1.2. |

The files are joined with the Hoyle data by `id`. `load_annotations_df` returns the full
table (tweet, metadata, decompositions, `created_at_day` and all labels), in the order of the
annotation file:

```python
from src.data.loader import load_annotations_df

df = load_annotations_df(
    "data/annotations/df_annotations_resolution_1.0.csv",
    "data/raw/sampled_tweets_senate_115-117.jsonl",
    "data/raw/gpt3.5_tweets_to_gen_all.jsonl",
)
```

### Setting

`cap_setting` (code) and `cap_setting_label` (name): the policy domain of the tweet, one of
the major topics of the Comparative Agendas Project (CAP). Every tweet has exactly one.

| Code | Setting | Code | Setting |
| --- | --- | --- | --- |
| 1 | Macroeconomics | 12 | Social Welfare |
| 2 | Civil Rights | 13 | Housing |
| 3 | Health | 14 | Domestic Commerce |
| 4 | Agriculture | 15 | Defense |
| 5 | Labor | 16 | Technology |
| 6 | Education | 17 | Foreign Trade |
| 7 | Environment | 18 | International Affairs |
| 8 | Energy | 19 | Government Operations |
| 9 | Immigration | 20 | Public Lands |
| 10 | Transportation | 21 | Culture |
| 11 | Law and Crime | 99 | Other |

### Characters

The actors the tweet casts in the three narrative roles. A column is empty if the tweet has
no character in that role.

| Column | Role |
| --- | --- |
| `hero` | who acts to solve the problem or is praised |
| `villain` | who causes the problem or is blamed |
| `victim` | who suffers from the problem |
| `focus` | the role the tweet centres on: `Hero`, `Villain` or `Victim`. Always one of the filled roles; empty if the tweet has no characters. |

`hero`, `villain` and `victim` take one of these categories:

| Category | Actor |
| --- | --- |
| `Author_Themselves` | the senator who posted the tweet |
| `Author_InGroup` | a group the author belongs to or speaks for ("we": their state, the US and its allies, …) |
| `Civilians_General` | the public, citizens in general |
| `Civilians_Identity` | people defined by a shared identity or situation (e.g. minority voters, asylum seekers) |
| `Congress` | Congress |
| `Government_Institution` | government agencies and departments (e.g. EPA, VA, FCC) |
| `Judicial_Institution` | courts |
| `Law_Enforcement` | police and other law enforcement |
| `Military` | the armed forces |
| `President Trump`, `President Biden` | the president |
| `Republican_General`, `Democrat_General` | the party or its members as a group |
| `Republican_Specific`, `Democrat_Specific` | a named Republican or Democrat |
| `Politician_Specific` | a named politician or public figure |
| `Private_Sector` | companies and industries |
| `NGO_Activist` | NGOs, activists and advocacy groups |
| `Media_General`, `Media_Specific` | the media in general, or a named outlet or journalist |
| `Foreign_State` | a foreign country or government |
| `Foreign_Organization` | an international organisation (e.g. UN, EU, NATO) |
| `NonState_Violent` | criminals and violent non-state actors (e.g. traffickers, cybercriminals) |
| `Abstract_Entity` | something that is not a person or group (e.g. a law, a trade agreement, a lake) |

### Moral foundations (MFT)

Moral Foundations Theory (Graham et al., 2013, _Advances in Experimental Social Psychology_ 47)
describes five foundations of moral reasoning, each with a virtue and a vice. Each of the ten
columns is `1` if the tweet appeals to that virtue or vice and `0` otherwise; a tweet can
appeal to several.

| Foundation | Virtue | Vice | Concern |
| --- | --- | --- | --- |
| Care | `care` | `harm` | protecting others from suffering, or harming them |
| Fairness | `fairness` | `cheating` | justice and equal treatment, or cheating and exploitation |
| Loyalty | `loyalty` | `betrayal` | standing by one's group or country, or betraying it |
| Authority | `authority` | `subversion` | respect for legitimate authority, order and tradition, or undermining them |
| Purity | `purity` | `degradation` | sanctity and the sacred, or degrading and contaminating it |

### Other columns

| Column | Content |
| --- | --- |
| `senator_name` | name of the senator |
| `nominate_dim1` | the senator's DW-NOMINATE score (first dimension): negative is liberal, positive is conservative |
| `president` | the president in office when the tweet was posted: `Trump` or `Biden` |
| `community_id_x` | community of the senator, the same in all five files (6 communities) <!-- TODO: which network and algorithm --> |
| `community_id_y` | community of the senator at the resolution in the file name (2 communities at 0.8 up to 6 at 1.2) |
| `component_id` | connected component of the tweet in the Mapper graph; empty if the tweet is in no node |

## Usage

Run the stages in order. Each stage reads the output of the previous one.

```bash
uv run python -m src.encoder
uv run python -m src.mapper
uv run python -m src.visualize
```

The settings are [Hydra](https://hydra.cc) configs in `conf/` (`data/`, `encoder/`, `mapper/`,
`visualize/`). Any value can be overridden on the command line, for example:

```bash
uv run python -m src.mapper mapper.cover.proximity_cubical_cover.n_intervals=400
```

In VS Code, the launch configurations _Encode Documents_, _Map to Graph_ and _Visualize Graph_
run the three stages.

| Output | Written by |
| --- | --- |
| `data/embeddings/decomposition/`: parquet dataset, one folder per `created_at_day`; every tweet with its metadata and `embedding` | `encode` |
| `data/mapper/decomposition/mapper_graph.json`: the Mapper graph, nodes and edges only | `map` |
| `data/mapper/decomposition/mapper_graph_extended.json`: the same graph with node information | `map` |

### The Mapper graph

Both files contain the same graph, with `nodes` (listed in time order) and `edges`
(`[source, target]` pairs of nodes that share tweets; the source lies in the earlier time
window, so edges point forward in time).

In `mapper_graph.json`, every node is just the list of its tweet ids, sorted by time:

```json
{"nodes": {"0": ["877516640719695873", "877557606486769664"], ...}, "edges": [[1, 21], ...]}
```

In `mapper_graph_extended.json`, every node has (times in ISO 8601, UTC):

| Field | Content |
| --- | --- |
| `ids` | the tweet ids, as in `mapper_graph.json` |
| `time_span` | start and end of the time window the node was clustered in |
| `items` | per tweet the fields set in `node_items` of `conf/mapper/default.yaml` (by default `id`, `datetime`, `decomposition`, `message`, `user_id`, `account_type`, `party`, `topic_idx`) |
| `topics` | per `topic_idx`: `count` in the node, `total_in_time_range` (tweets in the node's time window) and `overall` (all tweets) |

## Project structure

```
temporal-semantic-graph/
├── conf/                       # Hydra configs
│   ├── conf.yaml               # defaults: which data, encoder, mapper and visualize config
│   ├── data/senate.yaml        # paths of the downloaded dataset
│   ├── encoder/decomposition.yaml
│   ├── mapper/default.yaml     # lens, cover, clusterer, node fields
│   └── visualize/default.yaml
├── src/
│   ├── encoder.py              # stage 1 entry point
│   ├── mapper.py               # stage 2 entry point
│   ├── visualize.py            # stage 3 entry point
│   ├── data/loader.py          # loads the dataset and joins the annotations
│   ├── encoders/               # decomposition_encoder: tweets -> embeddings
│   ├── mappers/                # mapper_graph: embeddings -> simple and extended graph JSON
│   │                           # temporal_mapper: Mapper that keeps the time window of every node
│   └── utils/
├── data/
│   ├── raw/                    # put the downloaded dataset files here (git-ignored)
│   ├── annotations/            # our annotations: setting, characters, moral foundations
│   ├── embeddings/             # stage 1 output (git-ignored)
│   └── mapper/                 # stage 2 output (git-ignored)
├── pyproject.toml
└── uv.lock
```

## Citation

If you use this code or the annotations, please cite our paper:

```bibtex
@inproceedings{TODO,
  title  = {<Paper title>},
  author = {<Authors>},
  year   = {<Year>},
}
```

If you use the tweets or decompositions, please also cite Hoyle et al. (2023), see [Dataset](#dataset).

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The license does not
cover the dataset.
