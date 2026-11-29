# SO-101 in MuJoCo

Ambiente di simulazione per il progetto di robotica del II anno della Scuola Ortogonale.
Il braccio è un [SO-101](https://huggingface.co/docs/lerobot/en/so101) con la camera sul polso, come quello reale.

## Installazione

Serve Python ≥ 3.10.

```bash
git clone <url di questa repo>
cd ortogonale-so101
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python test.py                     # deve stampare 4 righe "ok"
python demo.py                     # apre il viewer e muove il braccio
```

Su macOS il viewer va lanciato con `mjpython demo.py`.

## L'API

È la stessa del SO-101 reale in [LeRobot](https://github.com/huggingface/lerobot)
(`SOFollower` con `use_degrees=True`), così il codice si porta sul robot vero.

```python
from sim import SimRobot
from tasks import CubesInBowl

task = CubesInBowl()
robot = SimRobot(task, seed=0, show=True)    # show=True apre il viewer
print(task.instruction)

obs = robot.get_observation()
# {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -50.0, "elbow_flex.pos": 30.0,
#  "wrist_flex.pos": 90.0, "wrist_roll.pos": 0.0, "gripper.pos": 0.0,
#  "wrist": array 480x640x3 uint8}

robot.send_action({"shoulder_pan.pos": 20, "gripper.pos": 100})  # posizioni obiettivo
robot.sleep(1 / 30)                                               # avanza la simulazione
```

- Giunti in gradi. Gripper da 0 (chiuso) a 100 (aperto).
- Il tempo simulato avanza solo con `robot.sleep()`. Sul robot vero sarebbe `time.sleep()`.
- `robot.score()` calcola il punteggio del task. Serve solo per valutare.

**Regola:** la policy usa solo `get_observation()`, `send_action()` e `sleep()`, cioè gli stessi dati del
robot vero. Leggere gli interni del simulatore (`robot._data`, le posizioni degli oggetti...) è barare.

## I task

| nome | istruzione | punteggio |
| --- | --- | --- |
| `cubes_in_bowl` | Metti tutti i cubi nella ciotola, il più velocemente possibile. | cubi nella ciotola |
| `kapla_tower` | Costruisci la torre più alta che puoi con le tavolette. | altezza in metri |
| `sort_blocks` | Metti in fila i blocchi numerati, in ordine crescente da sinistra a destra (visti dal robot). | frazione di coppie in ordine |

`python demo.py kapla_tower` per vederne uno. La disposizione degli oggetti dipende dal `seed`.
Al torneo ci saranno anche task nuovi: puntate su un sistema che generalizzi.

## File

- `sim.py`: il robot simulato
- `tasks.py`: i task (istruzione, scena, punteggio)
- `demo.py`: esempio di ciclo osservazione → azione
- `test.py`: test dell'ambiente
- `so101/`: modello MJCF del braccio, da [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) (Apache 2.0)

## Note

- Con le dita rivolte in basso il polso non permette di salire oltre circa 7 cm dal tavolo.
- Le tavolette Kapla sono alte 7.8 mm: afferrarle è difficile e la presa a volte scivola.
- Lo zero dei giunti e il campo visivo della camera sono da verificare sul robot reale.
