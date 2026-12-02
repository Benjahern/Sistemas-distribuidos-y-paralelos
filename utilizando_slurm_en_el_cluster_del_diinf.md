# Utilizando SLURM en el Cluster del DIINF

**Autor:** Cristóbal Acosta  
**Cargo:** Coordinador TI - DIINF - USACH  
**Institución:** Universidad de Santiago de Chile (USACH) - Departamento de Ingeniería Informática  
**Fecha:** Julio 2023  

---

## Hardware

El cluster del DIINF cuenta con **1 Login Node** y **4 Compute Nodes** conectados en la red USACH (acceso cableado):

```bash
$ ssh username@xi.diinf.usach.cl
```

### XI NetRaider 64 LT Servers

* **Batch Partition (2 Nodes)**
  * 2x 32-Core/64-Thread 3rd Gen AMD EPYC 7513
  * 256GB (16x16GB) DDR4-3200 ECC Registered SDRAM

* **GPU Partition (2 Nodes)**
  * 1x 24-Core/48-Thread 3rd Gen AMD EPYC 7443P
  * 128GB (8x16GB) DDR4-3200 ECC Registered SDRAM
  * 2x NVIDIA A30 for PCIe - 24GB HBM2 - 3584 CUDA, 336 Tensor Cores - PCIe 4.0 x16 / 1x NVLink for A30

---

## Acceso de Usuario (User Access)

* **Sistema Operativo:** Ubuntu 22.04 LTS
* `/home/xi` compartido por NFS (la carpeta del usuario es visible en todos los nodos).
* Dependiendo del requerimiento (`batch`, `GPU`), un usuario puede acceder a GPU o no.

```bash
$ ssh username@xi.diinf.usach.cl
$ pwd
/home/XI/username
$ sinfo --format="%.10P %.10D %.15N"
 PARTITION      NODES        NODELIST
    batch*          2    xicpu[02-03]
       GPU          2    xigpu[01-02]
```

---

## Software

* **SLURM 22.05.2:** *Cluster management and job scheduling system for [...] Linux clusters.*
  * Nos permite encolar $N$ trabajos en el cluster.
  * SLURM se preocupa de planificarlos (cuándo y dónde).
* OpenMPI 4.0.4
* C/C++ 11.3.0
* MATLAB R2021a
* Python 3.10.6
* COMSOL Multiphysics - Module AC/DC
* NVIDIA Driver 525.125.06 - CUDA 12.0
* NVIDIA HPC-SDK 22.1

*Referencia: [Quick Start User Guide](https://slurm.schedmd.com/quickstart.html)*

---

## SLURM: Definiciones

* **Node:** Recurso computacional (también conocido como servidor).
* **Partition:** Conjunto lógico de nodos (un nodo puede pertenecer a varias particiones). Puede considerarse como una cola (*queue*) con restricciones para los *jobs*.
* **Job:** Cantidad de recursos asignados a un usuario por un determinado tiempo.
* **Job Step:** Conjunto de tareas (posiblemente paralelas) en un *job*.

*Referencia: [Quick Start User Guide](https://slurm.schedmd.com/quickstart.html)*

---

## SLURM: Comandos Principales

* **`sinfo`**: Información sobre nodos y particiones.
* **`srun`**: Planificar un *job* o un *job step*.
* **`squeue`**: Consultar por *jobs* planificados en las particiones de SLURM.
* **`scancel`**: Señalizar un *job* o un *job step* (cancelarlo).
* **`sbatch`**: Correr un script.

*Referencia: [Quick Start User Guide](https://slurm.schedmd.com/quickstart.html)*

---

### `sinfo`

Consulta el estado de las particiones y nodos.

```bash
$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
batch*       up   infinite      2   idle xicpu[02-03]
GPU          up   infinite      2   down xigpu[01-02]

$ sinfo -R # --list-reasons
REASON               USER      TIMESTAMP           NODELIST
En mantencion        root      2023-07-04T11:38:47 xigpu[01-02]
```

*Documentación: [https://slurm.schedmd.com/sinfo.html](https://slurm.schedmd.com/sinfo.html)*

---

### `srun`

Ejecuta comandos y tareas en los nodos de cómputo.

```bash
$ srun /bin/hostname
xicpu02

$ srun -N 2 /bin/cat /etc/hostname # --nodes=<minnodes-[maxnodes]>
xicpu02
xicpu03

$ srun -N 2 /bin/false
srun: error: xicpu02: task 0: Exited with exit code 1
srun: error: xicpu03: task 1: Exited with exit code 1

$ srun -N 2 -n 3 /bin/hostname # --nodes=<minnodes-[maxnodes]> --ntasks=<number>
xicpu03
xicpu02
xicpu02
```

*Documentación: [https://slurm.schedmd.com/srun.html](https://slurm.schedmd.com/srun.html)*

---

### `squeue`

Muestra los trabajos en cola o en ejecución.

```bash
$ srun -N 2 -n 5 -J hang01 hang & # int main(){while(1);} # --job-name=<name>
$ srun -N 2 -n 5 -J hang02 hang &

$ squeue --format="%.10i %.13P %.13j %.10u %.10T %.10M %.15l %.10D %.20R"
     JOBID     PARTITION          NAME       USER      STATE       TIME      TIME_LIMIT      NODES     NODELIST(REASON)
       504         batch        hang01  slurmtest    RUNNING       3:56       UNLIMITED          2         xicpu[02-03]
       505         batch        hang02  slurmtest    RUNNING       3:53       UNLIMITED          2         xicpu[02-03]

$ squeue
JOBID PARTITION   NAME     USER ST  TIME NODES NODELIST(REASON)
  504     batch hang01 slurmtes  R 24:54     2 xicpu[02-03]
  505     batch hang02 slurmtes  R 24:51     2 xicpu[02-03]
```

*Documentación: [https://slurm.schedmd.com/squeue.html](https://slurm.schedmd.com/squeue.html)*

---

### `scancel`

Cancela trabajos en ejecución o en cola mediante su `JOBID`.

```bash
$ srun -N 2 -n 5 -J hang01 hang & # int main(){while(1);} # --job-name=<name>
$ srun -N 2 -n 5 -J hang02 hang &

$ scancel 504
srun: Job step aborted: Waiting up to 32 seconds for job step to finish.
slurmstepd: error: *** STEP 504.0 ON xicpu02 CANCELLED AT 2023-07-06T11:24:37 ***
srun: error: xicpu03: task 4: Terminated
srun: error: xicpu02: tasks 0-3: Terminated
[1]-  Exit 143                srun -N 2 -n 5 -J hang01 hang
```

*Documentación: [https://slurm.schedmd.com/scancel.html](https://slurm.schedmd.com/scancel.html)*

---

### `salloc`

Solicita una asignación de recursos interactiva.

```bash
# -p, --partition=<partition_names>
# -N, --nodes=<minnodes>[-maxnodes]|<size_string>
# -t, --time=<time>
# --mem-per-cpu=<size>[units]

$ salloc -p GPU -N 1 -t 01:00:00 --mem-per-cpu=1G
salloc: Granted job allocation 488
salloc: Waiting for resource configuration
salloc: Nodes xigpu01 are ready for job

$ nvidia-smi -L # login node
NVIDIA-SMI has failed

$ srun nvidia-smi -L # compute node con GPU
GPU 0: NVIDIA A30 (UUID: GPU-3404b858-1ee2-2e76-98be-a539d0b89ebd)
```

*Documentación: [https://slurm.schedmd.com/salloc.html](https://slurm.schedmd.com/salloc.html)*

---

### `sacct`

Una vez finalizada la tarea, es importante devolver los recursos:
* **Ventaja (para el usuario):** Las tareas corren inmediatamente en los recursos asignados.
* **Desventaja (para nosotros):** Los recursos deben liberarse (`exit`, `scancel`).

```bash
$ sacct # displays accounting data for all jobs and job steps...
JobID        JobName    Partition Account AllocCPUS State     ExitCode
------------ ---------- --------- ------- --------- --------- --------
488          interacti+ GPU       default         2 RUNNING        0:0
488.extern   extern               default         2 RUNNING        0:0
488.0        nvidia-smi           default         2 COMPLETED      0:0
488.1        hostname             default         2 COMPLETED      0:0
488.2        false                default         2 FAILED         1:0
```

*Documentación: [https://slurm.schedmd.com/sacct.html](https://slurm.schedmd.com/sacct.html)*

---

### `scontrol`

Permite inspeccionar el estado detallado de nodos, particiones, trabajos o reservas.

```bash
# node, partition, job, reservation
$ scontrol show node xigpu02 # <ENTITY>[=<ID>] or <ENTITY> [<ID>]
NodeName=xigpu02 Arch=x86_64 CoresPerSocket=24
   CPUAlloc=0 CPUEfctv=48 CPUTot=48 CPULoad=0.16
   AvailableFeatures=(null)
   ActiveFeatures=(null)
   Gres=gpu:A30:2(S:0)
   NodeAddr=xigpu02 NodeHostName=xigpu02 Version=22.05.2
   OS=Linux 5.15.0-76-generic #83-Ubuntu SMP Thu Jun 15 19:16:32 UTC 2023
   RealMemory=122240 AllocMem=0 FreeMem=126558 Sockets=1 Boards=1
   State=IDLE ThreadsPerCore=2 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
   Partitions=GPU
   BootTime=2023-07-11T09:11:35 SlurmdStartTime=2023-07-11T09:11:54
   LastBusyTime=2023-07-11T09:11:54
   CfgTRES=cpu=48,mem=122246M,billing=48,gres/gpu=2
```

*Documentación: [https://slurm.schedmd.com/scontrol.html](https://slurm.schedmd.com/scontrol.html)*

---

### `sbatch`

Envía un script para su ejecución en lote (*batch*).

```bash
$ sbatch job.slurm
Submitted batch job 509
```

Ejemplo de archivo `job.slurm`:

```bash
#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=job-%u-%x-%A.out # job-slurmtest-test-509.out
#SBATCH --error=job-%A.err

/bin/hostname
```

*Documentación: [https://slurm.schedmd.com/sbatch.html](https://slurm.schedmd.com/sbatch.html)*

---

## Job Array

Un *Job Array* permite sistematizar la creación de múltiples *jobs*:
* Opciones: `--array=1-30`, `--array=1,3,5,7`, `--array=1-7:2` `[1, 3, 5, 7]`
* Existe la variable de ambiente `SLURM_ARRAY_TASK_ID`.

```bash
#!/bin/bash
#SBATCH --job-name=job_array
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=1-7:2 # Se crean 4 jobs
#SBATCH --output=job-%A_%a.out # job-523_1.out, job-523_3.out, job-523_5.out...
#SBATCH --error=job-%A_%a.err  # job-523_1.err, job-523_3.err, job-523_5.err...

/bin/hostname
```

*Documentación: [https://slurm.schedmd.com/job_array.html](https://slurm.schedmd.com/job_array.html)*

---

## Contenedores

Es posible someter *jobs* en contenedores utilizando **Enroot** y **Pyxis**:

* **NVIDIA/Enroot** ([https://github.com/NVIDIA/enroot](https://github.com/NVIDIA/enroot))
  * *A simple, yet powerful tool to turn traditional container/OS images into unprivileged sandboxes.*
  * En general, los contenedores se utilizan para encapsular, lo cual no funciona bien en HPC.
  * Enroot modifica imágenes para crear contenedores "no tan aislados".
* **NVIDIA/Pyxis** ([https://github.com/NVIDIA/pyxis](https://github.com/NVIDIA/pyxis))
  * *Pyxis is a SPANK plugin for the Slurm Workload Manager. It allows unprivileged cluster users to run containerized tasks through the srun command.*
  * Se agregan nuevas opciones para utilizar con `srun`.

### Ejemplos con `srun`

```bash
$ srun --container-image=python:3.11.4 -p batch python3 --version
pyxis: importing docker image
Python 3.11.4
```

```bash
$ srun --container-image=alpine:3.18.2 -p batch grep PRETTY /etc/os-release
pyxis: importing docker image
PRETTY_NAME="Alpine Linux v3.18"

$ srun --container-image=alpine:3.18.2 -p batch \
  --container-mounts=/etc/os-release:/host/os-release \
  grep PRETTY /host/os-release
pyxis: importing docker image
PRETTY_NAME="Ubuntu 22.04.2 LTS"

$ srun --container-image=alpine:3.18.2 -p batch \
  --container-save="${HOME}/enroot_images/alpine:3.18.2.sqsh" \
  grep PRETTY /etc/os-release
pyxis: importing docker image
...
PRETTY_NAME="Alpine Linux v3.18"
```

Usando una imagen almacenada localmente en formato `.sqsh`:

```bash
# Acá utilizamos una imagen almacenada en ${HOME}/path/to/the/image
$ srun --container-image="${HOME}/enroot_images/alpine:3.18.2.sqsh" -p batch \
  grep PRETTY /etc/os-release
PRETTY_NAME="Alpine Linux v3.18"
```

### `sbatch` y Contenedores

```bash
$ sbatch container-job.slurm
Submitted batch job 584
```

Ejemplo de archivo `container-job.slurm`:

```bash
#!/bin/bash
#SBATCH --job-name=container-job
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:1 # -G 1
#SBATCH --output=job-%A.out
#SBATCH --error=job-%A.err

srun \
  --container-image="${HOME}/enroot_images/nvidia+cuda+12.2.0-base-ubuntu22.04.sqsh" \
  nvidia-smi
```

---

## Demo: Entrenando un Clasificador utilizando GPU y Contenedores con SLURM

* **Dataset:** MNIST
  * *A large database of handwritten digits that is commonly used for training various image processing systems.*
* **Modelo:** `tf.keras.models.Sequential`
  * Se obtiene la data.
  * Se divide en data de entrenamiento y data para testear.
  * Se crea el modelo y se entrena.
  * Se testea el resultado.

*Referencias:*
* [MNIST database - Wikipedia](https://en.wikipedia.org/wiki/MNIST_database)
* [TensorFlow 2 Quickstart for Beginners](https://www.tensorflow.org/tutorials/quickstart/beginner)