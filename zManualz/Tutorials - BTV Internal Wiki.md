BTV Internal Wiki

Home

Software & Algorithms

Home

HLT

Search

Private Public

DQM & Validation

Software & Algorithms

Performance & Calibration

Scale Factor Campaigns

CMS Docs

btv-wiki

Run3 Commissioning

Tutorials

btvNano (originally PFNano)

Tutorials

b-hive tutorial

Introduction

Prerequisites

Tutorial tasks

b-hive tutorial

Introduction

In this tutorial, you will learn to setup and use the b-hive framework in the context of jet <avour tagging. b-hive is a high-level framework for training state-of-the-art <avour tagging algorithms

on <at root ?les. It aims to provide full pipelines from dataset export to evaluation with state-of-the-art taggers, like ParticleNet and ParticleTransformer.

Developing and deploying jet/event tagging algorithms in the realm of high-energy physics (HEP) can be a complex endeavor, often hindered by application-speci?c obstacles such as

processing large datasets in root format, eIcient ML speci?c data provisioning, and accurate performance evaluation. To address these challenges, the b-hive framework provides a

streamlined, modular, and collaborative environment designed to simplify and enhance the work<ow of HEP researchers. A key feature of b-hive is that its top-level code is agnostic to

speci?c applications. Instead of embedding details directly, b-hive uses modules such as:

Model Type: Neural network architectures or ML frameworks like PyTorch .

Model Parameters: Hyperparameters like learning rate, batch size, optimizer, etc.

Physics Selection: Event selections or coffea processes.

Kinematic Phase Space Selection: e.g. pT > 30 GeV or angular distributions in terms of η.

Getting help

b-hive contact

mattermost channel

DP note

For questions, please contact the b-hive-contact.

Tutorial structure

In this tutorial, we cover the following functionalities of b-hive:

1. Installation and setup
1. Running a pipeline for dataset creation, training, and evaluation from end-to-end
1. Modi?cation of a tagger and training

The tutorial is meant to be followed in a self-guided manner. You will be prompted to do certain tasks by telling you what the desired outcome will be, without telling you how to do it. Using

the b-hive readme and source code with its documentation, you can ?nd out how to achieve your goal. In case you are stuck, you can click on the "hint" toggle box to get a hint. If you have

tried for more than 10 min on a problem, feel free to toggle also the solution with a working example.

Prerequisites

For this tutorial, you need access to a shell on either CERN's lxplus with /cvmfs and /eos access. For future development, we encourage you to also explore your local university

resources. You can also work on your laptop, but then you need to transfer the ?les needed for the tutorial via scp to your laptop.

EIcient training is only possible on resources with GPU access. It is highly encouraged to use an institute-managed GPU enabled machine if one is available. Otherwise, CERN provides

special lxplus nodes with GPU access for interactive computing. However, these are very high in demand and could result in some waiting time.

How to access a GPU node on CERN lxplus

Prerequesite: Clone b-hive project directory

Clone the repository via gitlab. You may use either ssh or https .

If you clone via ssh you will need to have a .ssh key set up with gitlab.

\# clone the repository with ssh

git clone ssh://git@gitlab.cern.ch:7999/cms-btv/b-hive.git

cd b-hive

If you alternatively clone via https will be required to enter your CERN credentials (username and password).

\# ALTERNATIVE: clone the repository with https

git clone https://git@gitlab.cern.ch:7999/cms-btv/b-hive.git

cd b-hive

Prerequesite: Getting training datasets

You should copy the training ?les before doing the tutorial. If you don't the training will be much slower but you can compensate for that by reducing the number of training and validation jets

as hinted in the tasks below. The samples used for the tutorial are stored on EOS in the following directory

/eos/cms/store/group/phys\_btag/b-hive/test\_files/data

These are used originally for the continuous integration tests of b-hive but will also be used for this tutorial. Please don't confuse their name as "test" datasets to be used in continuous

integration tests of the code integrity. This does not refer to the usual "training / test" split, in fact we will use these ?les to populate both the train and test datasets.

Speci?cally, we will use the input ?les for the High Level Trigger (HLT) algorithm training, which are located in /eos/cms/store/group/phys\_btag/b-hive/test\_files/data/hlt .

Copy to user EOS space

Local Cluster

If you are running on lxplus, copying the training ?les to your private storage on /eos/user/${USER:0:1}/$USER/ is recommended to avoid overly high concurrent access:

rsync -vaP /eos/cms/store/group/phys\_btag/b-hive/test\_files/data/hlt /eos/user/${USER:0:1}/$USER/training-samples

Access to EOS is slow, copying Fles before the tutorial is highly recommended!

The training ?les are stored on EOS, which is a distributed ?le system. Accessing ?les on EOS is slow, so it is recommended to copy the ?les to a local directory before starting the tutorial. If you attempt to run the tutorial directly from

EOS, you will experience very slow training times.

The total size of the ?les is 432M, make sure you have suIcient free space.

Prerequesite: Setup conda environment

We will set up b-hive in a conda environment. You have two options to activate a suitable environment. Due to licencing issues we will use miniforge instead of conda, which has the same

functionality. You can either use a miniforge installation which already has been prepared for this tutorial (recommended and fast) or install by yourself (needs to be done before tutorial

because it takes more than an hour).

Use prepared conda environment

Install miniforge and the b-hive conda environment

Activate the miniforge installation by executing

source /eos/user/u/uwillems/miniforge3/bin/activate

Then activate the conda environment for b-hive

conda activate b\_hive

You are done and can follow the tutorial.

Tutorial tasks link

1. Create a fork and set up b-hive

Tasks:

1. Create a fork and clone b-hive (if not already done)
1. Set up the conda environment (if not already done)
1. Prepare local setup ?le local\_setup.sh required by setup.sh , run setup.sh and index the law tasks

Go to the GitLab project page of b-hive to begin with the task: https://gitlab.cern.ch/cms-btv/b-hive

Hint: Create a personal fork of b-hive in GitLab

In case you are stuck how to create your personal fork of the project, you can ?nd some general information on git and the forking concept here in the GitLab documentation.

Hint: Clone the forked repository to your machine using git

The command git clone is the one you need. You can look up the use in the prerequisites.

Hint: ConFgure the local\_setup.sh script

In order to successfully set up b-hive, you need to provide some additional details in a ?le you have to create which is called local\_setup.sh . This ?le is not under version control, so it does not exist before you create it.

It is used to con?gure some environment variables. The variables $DATA\_PATH and $TESTDIRECTORY speci?es, where the outputs and test ?les will be written to (we recommend folder output inside b-hive repository). However

remember that you need suIcient space!

\# example local\_setup.sh

export DATA\_PATH=/YOUR/PATH/b-hive/output/

export LXUSERNAME=cern\_username

export TESTDIRECTORY=/YOUR/PATH/b-hive/tests/

Hint: Prepare the environment for b-hive

Make sure that the b-hive conda environment is installed and active (see prerequisistes). Now source the setup-script to set up the environment everything:

\# initialize needed environments

source setup.sh

\# init law tasks (needed to be executed only once!)

law index

Solution

Open the website https://gitlab.cern.ch/cms-btv/b-hive in a browser. You may need to authenticate with your CERN login credentials. In the top right corner of the b-hive project you see three buttons which show a bell (noti?cations), a

star (to favourite the project) next to a number, and a forking graph (to fork the project) with the text "Fork" next to a number. Click on the word "Fork" to open a new website, allowing you to specify the namespace of your fork. Click on

"Select a namespace", choose your CERN username, and create the fork by clicking on "Fork project".

Next, you need to clone the project using git . Open a fresh terminal on the cluster your are working on, create a new folder and proceed with the cloning. To do so, open your forked project in a browser. The address typically is

https://gitlab.cern.ch/<your CERN username>/b-hive . When clicking on the blue "Clone" button at the right hand-side of the page, a drop-down mini-page appears with the ssh path to the forked git project. Let's check out your

personal fork and add the original project as upstream:

git clone ssh://git@gitlab.cern.ch:7999/<your CERN username>/b-hive.git

cd b-hive

git remote add upstream ssh://git@gitlab.cern.ch:7999/cms-btv/b-hive.git

You now forked and cloned b-hive and should be ready to go!

Create a ?le called local\_setup.sh and add content like instructed above (see the relevant hint for more information). Then run:

\# initialize needed environments

source setup.sh

\# init law tasks (needed to be executed only once!)

law index

1. (Optional) Brief introduction to Law

Tasks:

1. Learn about law and how it orchestrates tasks and work<ows
1. Read the law con?g ?le for the b-hive project.
1. Identify the tasks and work<ows used in b-hive

Law can be used to build complex and large-scale task work<ows. This section can be ignored if you are already familiar with law.

The advantage of using LAW is that tasks can be organised in directed acyclic graphs (DAGs) that form pipelines.

At its core, Law helps you organize your analysis into tasks and work?ows.

A task is a unit of work, for example running an algorithm or processing a dataset.

A work?ow is a set of connected tasks with de?ned dependencies, represented as a directed acyclic graph (DAG).

Within the Law environment users should

1. DeDne tasks: Write Python classes that describe what to run and what output to produce.
1. Set dependencies: Specify which tasks depend on others. Law automatically builds the DAG.
1. Run work?ows: Use the Law command line interface to execute tasks. It will only run what is necessary.
1. Scale up: Switch between local tests, cluster execution, or grid submission by changing con?guration rather than code.
1. Comprehensive information can be found in this publication: M. Rieger, "End-to-End Analysis Automation over Distributed Resources with Luigi Analysis Work<ows".

b. More informations are available for example in the “Examples” section of the Law Github repository.

Tasks and parameters

In law, tasks are objects, which, as the name implies, should be implemented in such a way, that they ful?ll a speci?c task in the work<ow. They are de?ned and separated by purpose and may have dependencies to each other. As an

example, column<ow de?nes a task for the creation of histograms and a different task to make a plot of these histograms. The plotting task requires the histogram task to have already run, in order to have data to plot. This is

internally checked by the presence or absence of the corresponding output ?le from the required task. If the required ?le is not present, the required task will be automatically started with the corresponding parameters before the

called task.

A task is run with the command law run followed by the name of the task. A version, given by the argument --version , followed by the name of the version, is required.

In law, the intermediate results (=the outputs of the different tasks) are saved locally in the corresponding directory (given in the setup, the arguments to run the task are also used for the path). The name of the version also appears in

the path and should therefore be selected to match your purpose, for example --version tagger\_training\_20251001 . As the intermediate results are used to decide if a task further down the task tree should run or not, the version

argument allows for bookkeeping and storage of several intermediate results, where all other parameters would be equivalent.

Tasks in law are organized as a graph with dependencies. Therefore a "depth" for the different required tasks exists, depending on which task required which other task. In order to see the different required tasks for a single task, you

might use the argument --print-status -1 , which will show all required tasks and the existence or absence of their output for the given input parameters up to depth "-1", hence the deepest one. The called task with law run will

have depth 0. You might check the output path of a task with the argument --print-output , followed by the depth of the task. If you want a ?nished task to be run anew without changing the version (e.g. do a new histogram with

different binning), you might remove the previous outputs with the --remove-output argument, followed by the depth up to which to remove the outputs. There are three removal modes:

a (all: remove all outputs of the different tasks up to the given depth),

i (interactive: prompt a selection of the tasks to remove up to the given depth. For each task which output you decide to remove, you will be asked how you want to remove the potentially multiple outputs)

d (dry: show which ?les might be deleted with the same selection options, but do not remove the outputs).

The --remove-output argument does not allow the depth "-1", check the task tree with --print-output before selecting the depth you want. The removal mode can be already selected in the command, e.g. with --remove-output

1,a (remove all outputs up to depth 1).

Once the output has been removed, it is possible to run the task again. It is also possible to rerun the task in the same command as the removal by adding the y argument at the end. Therefore, removing all outputs of a selected task

(but not its dependencies) and running it again at once would correspond to the following command:

law run name\_of\_the\_task --version name\_of\_the\_version --remove-output 0,a,y

An example command to see the location of the output ?le after running a task using only law functions and the default arguments for the tasks would be:

law run name\_of\_the\_task --version name\_of\_the\_version --print-output 0

Law ConFg

The law con?g ?le ( law.cfg ) is a ?le that is used to de?ne the general parameters needed for law to run the created work<ow. In the case of b-hive, the work<ow corresponds to the different tasks of preparing and running a training

of a machine learning algorithm. Examples of the required parameters are the location of the data, the location of the output, some default values etc.

The full documentation of the law con?g ?le can be found in the law documentation.

Running remote

Law de?nes several possibilities to run the tasks on remote machines, e.g. htcondor or slurm. Several parameters for these remote machines can be de?ned in the law con?g ?le.

The --workflow argument of the law run command can be used to de?ne the remote machine to run the task on.

An example of such a submission to a remote machine would be:

law run name\_of\_the\_task --version name\_of\_the\_version --workflow htcondor

This command would submit a task with the version name\_of\_the\_version to the htcondor remote machines.

1. b-hive law tasks

Tasks:

1. Learn about the speci?c tasks de?ned within law available for b-hive
1. Create an overview for yourself of all tasks needed to train a machine learning algorithm with b-hive.

The orchestration of tasks within b-hive is managed by the LAW (Luigi Analysis Work<ow) Python package [law].

The preparation and utilization of the jet/event tagging models required several main steps de?ned as tasks in the b-hive architecture.

DatasetConstructorTask: creating a prepared and cleaned dataset in compressed format from Monte Carlo simulation typically saved in root ?les.

TrainingTask: the direct updating of the model's parameters using the prepared dataset in order to improve accuracy and decrease loss.

InferenceTask: the evaluation of the trained model's performance, typically on the independent dataset (an additional DatasetConstructorTask should be run here or will be requested by

the law pipeline).

ROCCurveTask: using predictions of the classes from the inference step to plot the Receiver Operating Characteristic (ROC) curve, showing the background rejection for different signal

eIciencies.

Hint: List all available tasks with law index --verbose

The command law index --verbose is the one you need. The expected output should be

indexing tasks

loading module

loading module

loading module

loading module

loading module

loading module

loading module

loading module

in 8 module(s)

'tasks.base', done

'tasks.dataset', done

'tasks.plotting', done

'tasks.training', done

'tasks.inference', done

'tasks.working\_point', done

'tasks.input\_plotter', done

'workflows.DeepFlavour', done

module 'workflows.DeepFlavour', 4 task(s):

- DeepJetRunHLT
- DeepJetRun
- DeepJetRunHLTPhase2
- ParticleNetRunHLT

module 'tasks.dataset', 1 task(s):

- DatasetConstructorTask

module 'tasks.training', 1 task(s):

- TrainingTask

module 'tasks.inference', 1 task(s):

- InferenceTask

module 'tasks.plotting', 1 task(s):

- ROCCurveTask

module 'tasks.working\_point', 1 task(s):

- WorkingPointTask

module 'tasks.input\_plotter', 2 task(s):

- InputHistogrammerTask
- HistogramPlotterTask

written 11 task(s) to index file '/path/to/folder/b-hive/.law/index'

Solution: Overview of all tasks

All tasks that are at hand are listed in the following together with their purpose:

DatasetConstructorTask : exports a dataset of root ?le to the training format

TrainingTask : trains a model

InferenceTask : runs the prediction on a dataset

ROCCurveTask : computes and plots the ROC on a prediction

WorkingPointTask : calculates working points on a prediction

InputHistogrammerTask : creates histograms of input features

HistogramPlotterTask : plot histograms of input features

All these need to be in ?les that are speci?ed in the law.cfg . Task that are in the tasks directory, are basic tasks, whereas the workflows directory speci?es full training pipelines, with the necessary parameters set.

4\. Running a workKow

Tasks:

1. Try to ?nd the most eIcient way to run all tasks from dataset creation to training, inference and performance evaluation with just one command (you don't have to run it for this part of

the tutorial, just understand the concept).

1. List the task tree for the command you found to list the dependencies of the task.
1. Learn about parameters for the tasks.

In addition to the tasks you learned about in the previous exercise, it is also important to learn about parameters used to steer the tasks. These parameters are provided when running a task

with law run <task> as command line arguments.

Let's explain some parameters:

--config : this speci?es the con?g that should be used

--dataset-version : this speci?es the version-tag that should be used, for example v\_01 , test\_new\_config\_1 , ...

--filelist : .txt ?le with input root ?les. This should be a ?le with absolut paths of the root ?les to read in. Streming with xrootd is possible since these ?les are read in by coffea.

--coffea-worker : number of workers that should be used to parallelize the conversion. On a large machine, this can be easily set to 32 or 64

--chunk-size : This speci?es the number of events/jets/datapoints that will be written to the target ?les. With the number of features, you can roughly estimate the resulting ?lesize. A

reasonable size would be 100000.

--debug : activate debug mode, where not the full ?leset is processed but only one per process. This is good for checking if the export is working without processing the full ?leset.

Many of these paramters, like chunk-size , coffea-worker have reasonable defaults set, while the filelist must explicitly be set (without, what would we read in anyway?!). Some of the

parameters are signi%cant whereas some others are insigini%cant. This refers to if a parameter changes the output or doesn't. For example the --coffea-worker parameter only changes the

parallelization but not what is done, whereas the config might change, what con?g is read in.

Hint: Law tasks are scheduled based on their dependencies

Law is used for datapipeline management. It parses arguments and checks if a task in the pipeline has already run or if it needs to be run prior before the speci?ed task can be executed. This is useful, if one wants to produce for

example a ROC curve or working points on a speci?ed dataset but the training has not run - so it is run automatically. If you run the ?nal task at the end of a work<ow, e.g. ROCCurveTask , then all other tasks will be scheduled to run

before by law.

Hint: Find out parameters for workNows

To learn, what parameters a tasks accepts, you can either have a look into the code, or type:

law run DatasetConstructorTask <TAB><TAB>

so press double-tab to list all acceptable parameters

law run DatasetConstructorTask

--chunk-size

--config

--debug

--help

--log-file

--print-deps

--print-status

--scheduler-host

--filelist

--verbose

--coffea-worker

--dataset-version

--fetch-output

--local-scheduler

--log-level

--print-output

--remove-output

--scheduler-port

--workers

or you can try put

law run DatasetConstructorTask --help

to receive an extensive list. Some of these parameters are by law, whereas others are de?ned in b-hive.

Hint: List task tree with --print-status -1

You can list the task tree with law using the following command

law run ROCCurveTask \

--dataset-version tutorial\_test \

--test-filelist test\_files.txt \

--config hlt\_run3 \

--n-threads 1 \

--model-name DeepJetHLT \

--batch-size 1000 \

--epochs 2 \

--training-version tutorial\_test \

--print-status -1

To see the dependencies, one runs the command for the task with --print-status -1 , which prints all prior tasks. The number speci?es the depth, whereas -1 denotes everything

Solution: Show task tree

To see the dependencies of a given task, one runs the command the task with --print-status -1 , which prints all prior tasks. The number speci?es the depth, whereas -1 denotes everything. Note that you will have to modify some

of the paths according to your local data structure.

law run ROCCurveTask \

--dataset-version tutorial\_test \

--test-filelist test\_files.txt \

--config hlt\_run3 \

--n-threads 1 \

--model-name DeepJetHLT \

--batch-size 1000 \

--epochs 2 \

--training-version tutorial\_test \

--print-status -1

\# output

print task status with max\_depth -1 and target\_depth 0

0 > ROCCurveTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test, training\_precision

│

=float32, test\_dataset\_version=dataset\_version\_01, testing\_precision=float32, training\_version=tutorial\_test, epochs=2, model\_name=DeepJetHLT

│

, n\_threads=1, batch\_size=1000, learning\_rate=0.001, optimizer=AdamW, loss\_function=CrossEntropyLoss, betas=0.95,0.999, eps=1e-06, lr\_schedul

│

er=epoch\_lin\_decay, lr\_decay\_factor=0.01, mixed\_precision=False, use\_torch\_compile=False, torch\_compile\_mode=default, attack=nominal, attack\_

│

magnitude=0.0, attack\_iterations=1, attack\_individual\_factors=False, attack\_reduce=True, attack\_restrict\_impact=-1.0, attack\_overshoot=0.02,

│

attack\_uncertainty=1.0, test\_attack=nominal, test\_attack\_magnitude=0.0, test\_attack\_iterations=1, test\_attack\_individual\_factors=False, test\_

│

attack\_reduce=True, test\_attack\_restrict\_impact=-1.0, test\_attack\_overshoot=0.02, test\_attack\_uncertainty=1.0)

│

LocalDirectoryTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/ROCCurveTask/hlt\_run3/tutorial\_test/dataset\_version\_01/tutorial\_tes

│

t/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal)

│

absent

│

├──1 > TrainingTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test, training\_precis

│ │

ion=float32, training\_version=tutorial\_test, epochs=2, model\_name=DeepJetHLT, n\_threads=1, batch\_size=1000, learning\_rate=0.001, optimizer

│ │

=AdamW, loss\_function=CrossEntropyLoss, betas=0.95,0.999, eps=1e-06, lr\_scheduler=epoch\_lin\_decay, lr\_decay\_factor=0.01, mixed\_precision=F

│ │

alse, use\_torch\_compile=False, torch\_compile\_mode=default, attack=nominal, attack\_magnitude=0.0, attack\_iterations=1, attack\_individual\_fa

│ │

ctors=False, attack\_reduce=True, attack\_restrict\_impact=-1.0, attack\_overshoot=0.02, attack\_uncertainty=1.0, loss\_weighting=False, resume\_

│ │

training=False, resume\_epoch=False, extend\_training=0, train\_val\_split=0.85, n\_train\_files=-1)

│ │

training\_metrics: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test/D

│ │

eepJetHLT/epochs\_2/nominal/training\_metrics.npz)

│ │

absent

│ │

validation\_metrics: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test

│ │

/DeepJetHLT/epochs\_2/nominal/validation\_metrics.npz)

│ │

absent

│ │

model: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test/DeepJetHLT/e

│ │

pochs\_2/nominal/model\_1.pt)

│ │

absent

│ │

best\_model: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test/DeepJet

│ │

HLT/epochs\_2/nominal/best\_model.pt)

│ │

absent

│ │

│ └──2 > DatasetConstructorTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test, tr

│

aining\_precision=float32, chunk\_size=100000)

│

file\_list: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/processed

│

\_files.txt)

│

absent

│

histogram: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/histogram

│

.npy)

│

absent

│

weights: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/weights.jso

│

n)

│

absent

│

├──1 > InferenceTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test, training\_preci

│ │

sion=float32, test\_dataset\_version=dataset\_version\_01, testing\_precision=float32, training\_version=tutorial\_test, epochs=2, model\_name=Dee

│ │

pJetHLT, n\_threads=1, batch\_size=1000, learning\_rate=0.001, optimizer=AdamW, loss\_function=CrossEntropyLoss, betas=0.95,0.999, eps=1e-06,

│ │

lr\_scheduler=epoch\_lin\_decay, lr\_decay\_factor=0.01, mixed\_precision=False, use\_torch\_compile=False, torch\_compile\_mode=default, attack=nom

│ │

inal, attack\_magnitude=0.0, attack\_iterations=1, attack\_individual\_factors=False, attack\_reduce=True, attack\_restrict\_impact=-1.0, attack\_

│ │

overshoot=0.02, attack\_uncertainty=1.0, test\_attack=nominal, test\_attack\_magnitude=0.0, test\_attack\_iterations=1, test\_attack\_individual\_f

│ │

actors=False, test\_attack\_reduce=True, test\_attack\_restrict\_impact=-1.0, test\_attack\_overshoot=0.02, test\_attack\_uncertainty=1.0)

│ │

prediction: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/InferenceTask/hlt\_run3/tutorial\_test/dataset\_version\_01/t

│ │

utorial\_test/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal/prediction.npy)

│ │

absent

│ │

process: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/InferenceTask/hlt\_run3/tutorial\_test/dataset\_version\_01/tuto

│ │

rial\_test/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal/process.npy)

│ │

absent

│ │

truth: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/InferenceTask/hlt\_run3/tutorial\_test/dataset\_version\_01/tutori

│ │

al\_test/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal/truth.npy)

│ │

absent

│ │

kinematics: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/InferenceTask/hlt\_run3/tutorial\_test/dataset\_version\_01/t

│ │

utorial\_test/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal/kinematics.npy)

│ │

absent

│ │

inference\_time: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/InferenceTask/hlt\_run3/tutorial\_test/dataset\_version\_

│ │

01/tutorial\_test/DeepJetHLT/epochs\_2/nominal/test\_attack\_nominal/inference\_time.npy)

│ │

absent

│ │

│ ├──2 > TrainingTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test, training\_pre

│ │ │

cision=float32, training\_version=tutorial\_test, epochs=2, model\_name=DeepJetHLT, n\_threads=1, batch\_size=1000, learning\_rate=0.001, opt

│ │ │

imizer=AdamW, loss\_function=CrossEntropyLoss, betas=0.95,0.999, eps=1e-06, lr\_scheduler=epoch\_lin\_decay, lr\_decay\_factor=0.01, mixed\_pr

│ │ │

ecision=False, use\_torch\_compile=False, torch\_compile\_mode=default, attack=nominal, attack\_magnitude=0.0, attack\_iterations=1, attack\_i

│ │ │

ndividual\_factors=False, attack\_reduce=True, attack\_restrict\_impact=-1.0, attack\_overshoot=0.02, attack\_uncertainty=1.0, loss\_weighting

│ │ │

=False, resume\_training=False, resume\_epoch=False, extend\_training=0, train\_val\_split=0.85, n\_train\_files=-1)

│ │ │

training\_metrics: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_tes

│ │ │

t/DeepJetHLT/epochs\_2/nominal/training\_metrics.npz)

│ │ │

absent

│ │ │

validation\_metrics: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_t

│ │ │

est/DeepJetHLT/epochs\_2/nominal/validation\_metrics.npz)

│ │ │

absent

│ │ │

model: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test/DeepJetHL

│ │ │

T/epochs\_2/nominal/model\_1.pt)

│ │ │

absent

│ │ │

best\_model: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/TrainingTask/hlt\_run3/tutorial\_test/tutorial\_test/Deep

│ │ │

JetHLT/epochs\_2/nominal/best\_model.pt)

│ │ │

absent

│ │ │

│ │ └──3 > DatasetConstructorTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=tutorial\_test,

│ │

training\_precision=float32, chunk\_size=100000)

│ │

file\_list: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/proces

│ │

sed\_files.txt)

│ │

absent

│ │

histogram: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/histog

│ │

ram.npy)

│ │

absent

│ │

weights: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_test/weights.

│ │

json)

│ │

absent

│ │

│ └──2 > DatasetConstructorTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=dataset\_version\_0

│

1, training\_precision=float32, chunk\_size=100000)

│

file\_list: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/proc

│

essed\_files.txt)

│

absent

│

histogram: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/hist

│

ogram.npy)

│

absent

│

weights: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/weight

│

s.json)

│

absent

│

└──1 > DatasetConstructorTask(debug=False, terminal\_plot=False, config=hlt\_run3, verbose=False, seed=123456, dataset\_version=dataset\_version\_01,

training\_precision=float32, chunk\_size=100000)

file\_list: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/process

ed\_files.txt)

absent

histogram: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/histogr

am.npy)

absent

weights: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/dataset\_version\_01/weights.j

son)

absent

5\. Prepare datasets for running a training

Tasks:

1. Make sure the required ?les are copied from EOS CMS BTV location to your local ?lesystem (see prerequisites if not already done).
1. Create two ?le lists named training\_files.txt and test\_files.txt which contain at least two ?les for training and at least one ?le for testing.
1. Run Dataset Construction with the appropriate task (should take about 2 min).
1. Check the output ?les.

Having discussed the different tasks and the complete pipeline, we will now follow the steps of the pipeline. Although it would be possible just to enter one command and have everything be

done in one go, for the bene?t of the tutorial we will follow each of the individual steps.

First, we have to create the datasets for the training. This is done using the DatasetConstructorTask . It requires as input argument a ?lelist as .txt-?le with input ROOT ?les. Note that you

will have to run twice, once for the training and once for the test dataset.

Hint: Find and copy Fles needed for tutorial

As discussed in the prerequisits, the test ?les are saved in

/eos/cms/store/group/phys\_btag/b-hive/test\_files/data

You should already have copied them to a local path or downloaded them. If you have not done yet, do it now:

\# if you work on lxplus

rsync -vaP /eos/cms/store/group/phys\_btag/b-hive/test\_files/data/hlt /eos/user/${USER:0:1}/$USER/training-samples

\# if you do not work on lxplus

rsync -vaP <cern username>@lxplus.cern.ch:/eos/cms/store/group/phys\_btag/b-hive/test\_files/data/hlt /fast/disk/training-samples/

The HLT test-?les should be used with the hlt\_run3 con?g, whereas oline may utilize part\_run3\_lt .

You should have copied three ?les:

out\_QCD\_2000\_test.root

out\_TT\_11.root

out\_TT\_1.root

Hint: Create Fle lists

We need to create two ?lelist: training\_files.txt and test\_files.txt . This can be either done manually, or with a simple bash command:

\# find all files - works also in nested dirs (might have to change path if working locally)

find /eos/user/${USER:0:1}/$USER/training-samples/hlt -type f -name "\*.root" > all\_files.txt

\# put the first 2 files into training

head -n 2 all\_files.txt > training\_files.txt

\# put last 1 into test

tail -n 1 all\_files.txt > test\_files.txt

\# Let's check what we have created here

echo "Training files:"

cat training\_files.txt

echo "Test files:"

cat test\_files.txt

Solution: Run dataset construction

Create the ?le lists:

find /eos/user/${USER:0:1}/$USER/training-samples/hlt -type f -name "\*.root" > all\_files.txt

\# put the first 2 files into training

head -n 2 all\_files.txt > training\_files.txt

\# put last 1 into test

tail -n 1 all\_files.txt > test\_files.txt

\# Let's check what we have created here

echo "Training files:"

cat training\_files.txt

echo "Test files:"

cat test\_files.txt

Then, run the dataset construction:

law run DatasetConstructorTask --dataset-version tutorial\_01 --filelist training\_files.txt --chunk-size 30000 --config hlt\_run3

The logs inform you about number of root ?les in your dataset, used custom coffea processor, number of created compressed training ?les and the spent time:

Dataset construction

Number of files: 2

Processor: LZ4Processing

Preprocessing 100% ━━━━━━━━━━━━━━━━━━ 2/2 [ 0:00:00 < 0:00:00 | 15.5

file/s ]

Merging (local) 100% ━━━━━━━━━━━━━━━━━━ 2/2 [ 0:00:00 < 0:00:00 | ?

merges/s ]

Processing 100% ━━━━━━━━━━━━━━━━━━ 180/180 [ 0:01:55 < 0:00:00 | 1.5 chunk/s ]

Merging (local) 100% ━━━━━━━━━━━━━━━━━━ 180/180 [ 0:01:55 < 0:00:00 | ?

merges/s ]

Start merging files

/YOUR/PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/file\_0.lz4

/YOUR/PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/file\_1.lz4

/YOUR/PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/file\_2.lz4

Merging... 0:00:11 ━━━━━━━━━━━━━━━━━━ 100% 0:00:00 180/180 its

In the end of any law proces you should receive the message:

This progress looks :) because there were no failed tasks or missing dependencies

The DatasetConstructorTask should run without error. To check the outputs, we can run:

law run DatasetConstructorTask --dataset-version tutorial\_01 --config hlt\_run3 --print-status 0

The output will provide us with the information whether the ?nal ?les have been created and what are their paths:

print task status with max\_depth 0 and target\_depth 0

0 > DatasetConstructorTask(debug=False, config=hlt\_run3, verbose=False, dataset\_version=tutorial\_01, chunk\_size=1000000)

file\_list: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/processed\_files.txt)

existent

histogram\_training: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/histogram\_training.npy)

existent

histogram\_test: LocalFileTarget(fs=local\_fs, path=/YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01/histogram\_test.npy)

existent

las run Dataset

Great, so we see that we have created the ?les. You can also call

ls /YOUR\_PATH/b-hive/output/DatasetConstructorTask/hlt\_run3/tutorial\_01

to see all the ?les that are in there:

file\_0.lz4

file\_1.lz4

file\_2.lz4

histogram.npy

processed\_files.txt

weights.json

Here file\_{i}.lz4 are the compressed ?les with jet information, processed\_files.txt contains the list of created lz4 ?les and weights.json saves metadata of chunksizes and sum of weights per ?le which help to economy time

in future.

6\. Run a training and evaluate performance

Tasks:

1. Run training using the outputs of the dataset constructor task
1. Monitor loss and accuracy as a function of the epochs in the log ?les
1. Plot ROC curve to evaluate performance of training

Now we are ready to run a training. The minimal required information is the training version, training dataset, con?guration ?le, model name and number of epochs (there are much more

parameters, check them all with --help).

Hint: Run a training

You can run a training with the following command:

law run TrainingTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --config hlt\_run3 --model-name DeepJetHLT --epochs 3

Hint: Inspect log Fles

The logs contain a lot of useful information. Let's go through this.

Firstly, there are law logs, telling that Dataset is already created so we can start TrainingTask with indicated and default values of parameters.

INFO:

INFO:

INFO:

INFO:

INFO:

luigi-interface

luigi-interface

luigi-interface

luigi-interface

luigi-interface

\-

Informed scheduler that task

TrainingTask\_nominal\_False\_1\_cc949942ba

has status

PENDING

Informed scheduler that task

DatasetConstructorTask\_100000\_hlt\_run3\_tutorial\_01\_b65f628513

has status

DONE

Done scheduling tasks

Running Worker with 1 processes

[pid 4099865] Worker Worker(salt=1770702037, workers=1, host=lxplus9106.cern.ch, username=pkashko, pid=4099865) running

TrainingTask(debug=False, terminal\_plot=False, config=hlt\_r

Then you have information about training data. The ?les are divided for training and validation. You also see number of jets in each ?le:

Loading Dataset

#Train files: 2

#Val files: 1

chunk\_sizes: [30000 30000 19499]

As we have unequal number of jet classes in our data we need to deal with it, otherwise the performance will be poor. This can be done in 2 ways either loss or reference class reweighting. The last one is the default, so you have

estimated number of jets for training and validation (some variation may have place to the randomness of the selection procees).

Using weighted sampling

Estimated number of jets/events in training (after reweighing):

22,528

Estimated number of jets/events in validation (after reweighing): 7,168

The rest technical details regarding advesarial attacks, name and size of the model etc.:

Applying nominal attack (attack\_magnitude=0.0, n\_iterations=1, attack\_uncertainty=1.0).

Dataset construction

Precision of training dataset is set to float32

Precision of validation dataset is set to float32

Model:

DeepJetHLT

Optimizer: AdamW

Scheduler: epoch\_lin\_decay

Total number of parameters: 251,722

Start training on cpu

Finally you have live moving logs of the training process (your numbers may be slightly different).

Start training on cpu

Epoch 1 of 3

entering traing loop

Training...

| Average loss:

Average loss: 1.5810

Average accuracy: 46.6220

Validation... | Average loss:

Validation loss: 1.3977

Validation accuracy: 67.2352

Epoch 2 of 3

entering traing loop

Training...

| Average loss:

Average loss: 1.1716

Average accuracy: 68.5236

Validation... | Average loss:

Validation loss: 1.0556

Validation accuracy: 71.4304

Epoch 3 of 3

entering traing loop

Training...

| Average loss:

Average loss: 1.0606

Average accuracy: 70.0950

Validation... | Average loss:

Validation loss: 1.0671

Validation accuracy: 71.3378

Training finished.

1\.5810 | Batch loss: 1.2451 | lr: 0.00100 0:02:47 ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 Speed: 0.1 b/s | 22/~22 its

1\.3977 | Batch loss: 1.4296 0:00:14 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 0.44 b/s | 7/~7 its

1\.1716 | Batch loss: 1.1285 | lr: 0.00100 0:00:14 ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 Speed: 1.5 b/s | 22/~22 its

1\.0556 | Batch loss: 1.0221 0:00:01 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 6.25 b/s | 7/~7 its

1\.0606 | Batch loss: 1.0251 | lr: 0.00001 0:00:08 ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 Speed: 2.8 b/s | 22/~22 its

1\.0671 | Batch loss: 1.0546 0:00:01 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:00 3.43 b/s | 7/~7 its

I hope you are as excited as us to see the loss and accuracy improve!

Hint: How to create ROC curves

Finally let's plot some ROC curves to check the performance of our NN classi?er. For that purpose we should indicate the test dataset:

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --test-filelist test\_files.txt --test-dataset-version tutorial\_test\_files\_01 --config hlt\_run3 --model-name DeepJe

Now if you check prior, which tasks already ran, you will realise that we have not run a prediciton! This is however not a problem, since law recognizes this and rund the tasks itself: ?rstly the DatasetConstructorTask to create test

dataset, then the InferenceTask the run the trained model on test data and ?nally ROCCurveTask to produce plots.

INFO:

INFO:

INFO:

INFO:

INFO:

luigi-interface

luigi-interface

luigi-interface

luigi-interface

luigi-interface

\-

Informed scheduler that

Informed scheduler that

Informed scheduler that

Informed scheduler that

Done scheduling tasks

task

task

task

task

ROCCurveTask\_nominal\_False\_1\_355aa54dfa

has status

PENDING

DatasetConstructorTask\_100000\_hlt\_run3\_tutorial\_test\_fi\_31c2427013

InferenceTask\_nominal\_False\_1\_355aa54dfa

has status

PENDING

TrainingTask\_nominal\_False\_1\_5f644902fa

has status

DONE

has status

PENDING

Now you can have a look at the results located in the indicated paths and maybe start training your tagger on a real dataset! ;)

7\. Investigate your dataset before diving into training

Copy prepared Jupyter Notebook to your /eos space:

cp /eos/cms/store/group/phys\_btag/b\_hive\_HLT/Investigation\_input\_dataset.ipynb /eos/user/u/username/...

Log into Swan ( https://swan-k8s.cern.ch/user/username/lab ), change paths for output and b-hive accordingly and see the plots. Change the BASE\_PATH to your data and check the

results.

8\. Adapt a DeepJetHLT model with fewer input features

You want to train a DeepJetHLT model with only the following input features:

cpf features

vtx features

"jet\_pfcand\_deta",

"jet\_pfcand\_dphi",

"jet\_pfcand\_pt\_log",

"jet\_pfcand\_energy\_log",

"jet\_pfcand\_eta",

"jet\_pfcand\_charge",

"jet\_pfcand\_track\_chi2",

"jet\_pfcand\_track\_qual",

"jet\_pfcand\_dz",

"jet\_pfcand\_dzsig",

"jet\_pfcand\_dxy",

"jet\_pfcand\_dxysig",

"jet\_pfcand\_etarel",

"jet\_pfcand\_trackjet\_d3d",

"jet\_pfcand\_trackjet\_d3dsig",

"jet\_sv\_deta",

"jet\_sv\_dphi",

"jet\_sv\_pt\_log",

"jet\_sv\_mass",

"jet\_sv\_eta",

"jet\_sv\_dxy",

"jet\_sv\_dxysig",

"jet\_sv\_d3d",

"jet\_sv\_d3dsig"

Tasks:

1. Think about which ?les you have to modify to obtain the desired model.
1. Understand how in the DeepJetHLT model the input features are de?ned to be used in the model.
1. Create a new model (e.g. DeepJetHLT\_custom ) that only uses the above features and run a training with it. For simplicity, use the same training speci?cations (3 number of epochs) as

before.

1. Compare the performance of the new model with the original DeepJetHLT model.

Hint: Model deFnition

Check out the model DeepJetHLT in utils/models/deepjet.py .

Remember that we don't want you to modify the original DeepJetHLT model, but to create a new model (e.g. DeepJetHLT\_custom ). Perhaps you can use python class inheritance to simplify your life when creating a

DeepJetHLT\_custom class.

Hint: Which Fles to modify

Which ?les have information required for the model de?nition and where is it stated which model should be used for training?

Have a look at the dataset con?g ?le hlt\_run3.yml . Check out which features are already de?ned there and therefore part of your dataset!

You want to create a new model, so you have to modify the model de?nition ?le (in your case the utils/models/deepjet.py ) and the model loader .

Solution: Custom model deFnition

You only want to change the input features, so you can simply create a new model that inherits from DeepJetHLT and only changes the input features. You can do this by adding the following code snippet to the end of the ?le

utils/models/deepjet.py

class DeepJetHLT\_custom(DeepJetHLT):

cpf\_candidates = [

"jet\_pfcand\_deta",

"jet\_pfcand\_dphi",

"jet\_pfcand\_pt\_log",

"jet\_pfcand\_energy\_log",

"jet\_pfcand\_eta",

"jet\_pfcand\_charge",

\# "jet\_pfcand\_frompv",

\# "jet\_pfcand\_nlostinnerhits",

"jet\_pfcand\_track\_chi2",

"jet\_pfcand\_track\_qual",

"jet\_pfcand\_dz",

"jet\_pfcand\_dzsig",

"jet\_pfcand\_dxy",

"jet\_pfcand\_dxysig",

"jet\_pfcand\_etarel",

\# "jet\_pfcand\_pperp\_ratio",

\# "jet\_pfcand\_ppara\_ratio",

"jet\_pfcand\_trackjet\_d3d",

"jet\_pfcand\_trackjet\_d3dsig",

\# "jet\_pfcand\_trackjet\_dist",

\# "jet\_pfcand\_trackjet\_decayL",

\# "jet\_pfcand\_npixhits",

\# "jet\_pfcand\_nstriphits",

]

vtx\_features = [

"jet\_sv\_deta",

"jet\_sv\_dphi",

"jet\_sv\_pt\_log",

"jet\_sv\_mass",

"jet\_sv\_eta",

\# "jet\_sv\_ntrack",

\# "jet\_sv\_chi2",

"jet\_sv\_dxy",

"jet\_sv\_dxysig",

"jet\_sv\_d3d",

"jet\_sv\_d3dsig"

]

Due to the inheritance, all other parameters of the model remain unchanged and you don't need to copy the whole model code.

Remember to also add the model to the model loader !

class ModelName:

...

DeepJetHLT\_custom = "DeepJetHLT\_custom"

def BTaggingModels(model: str = "", \*args, \*\*kwargs):

match model:

...

case ModelName.DeepJetHLT\_custom:

from utils.models.deepjet import DeepJetHLT\_custom

return DeepJetHLT\_custom(\*args, \*\*kwargs)

Hint: Run training with custom model

Check how you ran the training before and simply specify the new model name.

Solution: Run training with custom model

You can now run a training with your custom model by specifying the model name:

law run TrainingTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --config hlt\_run3 --model-name DeepJetHLT\_custom --epochs 3

Hint: Compare performances

You can compare the performance of two trainings by running the ROCCurveTask for both trainings and plotting the results in one canvas. You can do this by specifying even the same training version, b-hive will know that you

speci?ed different model names

Hint: Evaluate the performance for the new model

Run a ROC curve task for your new training and compare it to the original DeepJetHLT model:

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --test-dataset-version tutorial\_test\_files\_01 --config hlt\_run3 --model-name DeepJetHLT\_custom --epochs 3

Solution: Compare performance

Run a ROC curve task for your new training and compare it to the original DeepJetHLT model:

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --test-dataset-version tutorial\_test\_files\_01 --config hlt\_run3 --model-name DeepJetHLT\_custom --epochs 3

You can see that if you specify the same name for the training versions, the outputs will be displayed in the same config/dataset\_version/training\_version path (e.g. tutorial\_training\_01 ) and only differ by the model name

(e.g. DeepJetHLT vs DeepJetHLT\_custom ). This way you can easily compare the performance of different models.

[uwillemsen@lx3bgpu2 tutorial\_training\_01]$ pwd

/your/b-hive/output/directory/ROCCurveTask/hlt\_run3/tutorial\_01/tutorial\_test\_files\_01/tutorial\_training\_01

[uwillemsen@lx3bgpu2 tutorial\_training\_01]$ ll

total 1

drwx------. 3 uwillemsen inst3a 3 Oct 2 15:36 DeepJetHLT

drwx------. 3 uwillemsen inst3a 3 Oct 2 19:23 DeepJetHLT\_custom

[uwillemsen@lx3bgpu2 tutorial\_training\_01]$ cd DeepJetHLT/epochs\_3/nominal/test\_attack\_nominal/

[uwillemsen@lx3bgpu2 test\_attack\_nominal]$ ll

total 1442

- rw-------. 1 uwillemsen inst3a

563 Oct 2 15:36 AUC\_TT\_all.npy

- rw-------. 1 uwillemsen inst3a 108752 Oct 2 15:36 roc\_TT\_bvsall.npy
- rw-------. 1 uwillemsen inst3a 43201 Oct 2 15:36 roc\_TT\_bvsall.pdf
- rw-------. 1 uwillemsen inst3a 143701 Oct 2 15:36 roc\_TT\_bvsall.png
- rw-------. 1 uwillemsen inst3a 70688 Oct 2 15:36 roc\_TT\_bvsc.npy
- rw-------. 1 uwillemsen inst3a 37954 Oct 2 15:36 roc\_TT\_bvsc.pdf
- rw-------. 1 uwillemsen inst3a 143627 Oct 2 15:36 roc\_TT\_bvsc.png
- rw-------. 1 uwillemsen inst3a 79360 Oct 2 15:36 roc\_TT\_bvsl.npy
- rw-------. 1 uwillemsen inst3a 39368 Oct 2 15:36 roc\_TT\_bvsl.pdf
- rw-------. 1 uwillemsen inst3a 143503 Oct 2 15:36 roc\_TT\_bvsl.png
- rw-------. 1 uwillemsen inst3a 70224 Oct 2 15:36 roc\_TT\_cvsb.npy
- rw-------. 1 uwillemsen inst3a 39727 Oct 2 15:36 roc\_TT\_cvsb.pdf
- rw-------. 1 uwillemsen inst3a 141936 Oct 2 15:36 roc\_TT\_cvsb.png
- rw-------. 1 uwillemsen inst3a 79712 Oct 2 15:36 roc\_TT\_cvsl.npy
- rw-------. 1 uwillemsen inst3a 40504 Oct 2 15:36 roc\_TT\_cvsl.pdf
- rw-------. 1 uwillemsen inst3a 143725 Oct 2 15:36 roc\_TT\_cvsl.png
- rw-------. 1 uwillemsen inst3a 89728 Oct 2 15:36 roc\_TT\_uds\_vs\_g.npy
- rw-------. 1 uwillemsen inst3a 38687 Oct 2 15:36 roc\_TT\_uds\_vs\_g.pdf
- rw-------. 1 uwillemsen inst3a 144639 Oct 2 15:36 roc\_TT\_uds\_vs\_g.png

The .npy ?les contain the actual ROC curve data, whereas the .png and .pdf ?les contain the plots. You can now write a small script to load the .npy ?les and plot them in one canvas to compare the performance of the two

models.

#%%

import numpy as np

import matplotlib.pyplot as plt

import mplhep as hep

import os

hep.style.use('CMS')

#%%

base\_path = 'put/your/b-hive/output/path/here'

HLT\_path = os.path.join(base\_path, 'ROCCurveTask/hlt\_run3/tutorial\_01/tutorial\_test\_files\_01/tutorial\_training\_01/DeepJetHLT/epochs\_3/nominal/test\_attack\_nominal/roc\_TT\_bvsl.npy')

customHLT\_path = os.path.join(base\_path,'ROCCurveTask/hlt\_run3/tutorial\_01/tutorial\_test\_files\_01/tutorial\_training\_01/DeepJetHLT\_custom/epochs\_3/nominal/test\_attack\_nominal/roc\_TT\_bvsl.npy')

AUC\_HLT\_path = os.path.join(base\_path, 'ROCCurveTask/hlt\_run3/tutorial\_01/tutorial\_test\_files\_01/tutorial\_training\_01/DeepJetHLT/epochs\_3/nominal/test\_attack\_nominal/AUC\_TT\_all.npy')

AUC\_customHLT\_path = os.path.join(base\_path,'ROCCurveTask/hlt\_run3/tutorial\_01/tutorial\_test\_files\_01/tutorial\_training\_01/DeepJetHLT\_custom/epochs\_3/nominal/test\_attack\_nominal/AUC\_TT\_all.npy')

\# %%

HLT\_roc = np.load(HLT\_path)

customHLT\_roc = np.load(customHLT\_path)

AUC\_HLT = np.load(AUC\_HLT\_path, allow\_pickle=True).item()

AUC\_customHLT = np.load(AUC\_customHLT\_path, allow\_pickle=True).item()

\# %%

plt.figure(figsize=(12,12))

plt.plot(HLT\_roc[1], HLT\_roc[0], label=fr'DeepJet HLT, $AUC={AUC\_HLT["bvsl"]:.3f}$', color='tab:blue')

plt.plot(customHLT\_roc[1], customHLT\_roc[0], label=fr"Custom DeepJet HLT, $AUC={AUC\_customHLT['bvsl']:.3f}$", color='tab:orange')

plt.xlabel('b-id.')

plt.ylabel('l mis-id.')

plt.yscale('log')

\# plt.title('ROC Curve Comparison')

plt.legend()

plt.grid(True)

hep.cms.label(llabel='Private Work (Simulation)', loc=0, com=13.6)

plt.tight\_layout()

plt.xlim(0.2, 1)

plt.ylim(1e-4, 1)

plt.show()

9\. Create a DeepJetHLT model with global features (Advanced)

You want to add a DeepJetHLT model that additionally includes the following features:

"jet\_eta"

"jet\_phi"

"jet\_pt\_corr"

"jet\_ncand"

"jet\_energy\_log"

Tasks:

1. Think about which ?les you have to modify to add a model with these features.
1. Understand what you have to change compared to the original DeepJetHLT and your custom model from Excercise 7. Is it suIcient to just add the global features to the model de?nition?
1. Add global\_features as input category to the model and modify the init and forward functions accordingly.
1. Train the new model (e.g. DeepJetHLT\_withGlobal ) with a new dataset con?g (e.g. hlt\_run3\_withGlobal.yml ) that includes the above features as global features.
1. Evaluate the performance of the new model (and you can compare it to the other two DeepJetHLT trainings using the roc curve comparison script from the last solution of Excercise 7).

Hint: Which Fles to modify

Remember that we don't want you to modify the original DeepJetHLT model or dataset con?guration ?le, but to create a new model class via inheritance (e.g. DeepJetHLT\_withGlobal ) and a new dataset con?guration ?le (e.g.

hlt\_run3\_withGlobal.yml via copy-pasting).

You will have to modify the model de?nition inside your custom model class in utils/models/deepjet.py and add custom selections in your dataset con?guration ?le that copies the configs/hlt\_run3.yml con?g.

Hint: Dataset conFg

If you inspect the hlt\_run3.yml con?g ?le, you will see that 4 of the 5 desired features are already included as global features inside the dataset. However, instead of jet\_energy\_log the con?g only contains jet\_energy . So you

will have to add jet\_energy\_log via custom feature creation and create a new dataset. Start by copy-pasting the hlt\_run3.yml con?g to a new con?g ?le hlt\_run3\_withGlobal.yml and add the global\_custom\_features section.

Hint: Model deFnition

Check out the model DeepJetHLT in utils/models/deepjet.py . You can see that the model takes cpf\_features and vtx\_features as inputs. So for global features you will have to add a new category global\_features , similar to

here.

However, this is not suIcient if you want to perform a training with global features. You also have to modify the init and forward functions of the model to include the global features in the model architecture. You can do this by

checking out how the DeepJet model includes global features here.

Hint: ModiFcations to the model deFnition

The modi?cations to the init function can be copied from here and the modi?cations to the forward function can be copied from here and here.

Hint: Run training with custom global features

Check how you ran the training ran before, but now you need to not only specify the new model name, but also the new dataset version and the new dataset con?g.

Solution: Train DeepJetHLT with custom global features

When looking at hlt\_run3.yml you will see that 4 of the 5 desired features are already included as global features inside the dataset. However, instead of jet\_energy\_log the con?g only contains jet\_energy . So you will have to

add jet\_energy\_log via custom feature creation to your dataset. Therefore you can copy-paste the hlt\_run3.yml con?g to a new con?g ?le hlt\_run3\_withGlobal.yml and add the following lines:

global\_custom\_features:

- jet\_energy\_log: "np.where(np.isnan(np.log(jet\_energy)), -1e3, np.log(jet\_energy))"

Then re-run the DatasetConstructorTask with the new con?g ?le, to ensure that the new feature is included in your dataset:

law run DatasetConstructorTask --dataset-version tutorial\_02 --filelist /home/home1/institut\_3a/uwillemsen/code/b-hive/tests/data/hlt/training\_files.txt --config hlt\_run3\_withGlobal --chunk-size 30000

Now you can create a new model class that inherits from DeepJetHLT and adds the global features. Note that you also have to modify the init and forward functions of the model to include the global features in the model

architecture.

The input dimension of the global features need to be included into the consideration with

global\_dim, cpf\_dim, \_, vtx\_dim, \_ = self.all\_model\_features\_length()

dense\_clas\_dim\_full = [sum(lstm\_dim) + global\_dim] + dense\_clas\_dim

and you need to add a batch normalization layer for the global features:

self.global\_bn = torch.nn.BatchNorm1d(global\_dim, eps=0.001, momentum=0.6)

Finally, you need to modify the forward function to include the global features in the model architecture:

global\_features, cpf\_features, \_, vtx\_features = inpt[0], inpt[1], inpt[2], inpt[3]

global\_features = self.global\_bn(global\_features)

and the global features need to be concatenated with the other features before passing them to the dense classi?er:

fts = torch.cat((global\_features, cpf, vtx), dim=1)

fts = self.DenseClassifier(fts)

The complete model de?nition looks like this:

class DeepJetHLTwithGlobal(DeepJetHLT):

global\_features = [

"jet\_eta",

"jet\_phi",

"jet\_pt\_corr",

"jet\_ncand",

"jet\_energy\_log",

]

cpf\_candidates = [

"jet\_pfcand\_deta",

"jet\_pfcand\_dphi",

"jet\_pfcand\_pt\_log",

"jet\_pfcand\_energy\_log",

"jet\_pfcand\_eta",

"jet\_pfcand\_charge",

"jet\_pfcand\_frompv",

"jet\_pfcand\_nlostinnerhits",

"jet\_pfcand\_track\_chi2",

"jet\_pfcand\_track\_qual",

"jet\_pfcand\_dz",

"jet\_pfcand\_dzsig",

"jet\_pfcand\_dxy",

"jet\_pfcand\_dxysig",

"jet\_pfcand\_etarel",

"jet\_pfcand\_pperp\_ratio",

"jet\_pfcand\_ppara\_ratio",

"jet\_pfcand\_trackjet\_d3d",

"jet\_pfcand\_trackjet\_d3dsig",

"jet\_pfcand\_trackjet\_dist",

"jet\_pfcand\_trackjet\_decayL",

"jet\_pfcand\_npixhits",

"jet\_pfcand\_nstriphits",

]

vtx\_features = [

"jet\_sv\_deta",

"jet\_sv\_dphi",

"jet\_sv\_pt\_log",

"jet\_sv\_mass",

"jet\_sv\_eta",

"jet\_sv\_ntrack",

"jet\_sv\_chi2",

"jet\_sv\_dxy",

"jet\_sv\_dxysig",

"jet\_sv\_d3d",

"jet\_sv\_d3dsig"

]

def \_\_init\_\_(self,

config,

cpf\_conv = [64, 32, 32, 8],

vtx\_conv = [64, 32, 32, 8],

n\_layers\_lstm = 1,

lstm\_dim = [150, 50],

dense\_clas\_dim = [200, 100, 100, 100, 100, 100, 100, 100, 100],

\*\*kwargs

):

super().\_\_init\_\_(config, \*\*kwargs)

global\_dim, cpf\_dim, \_, vtx\_dim, \_ = self.all\_model\_features\_length()

cpf\_conv = [cpf\_dim] + cpf\_conv

vtx\_conv = [vtx\_dim] + vtx\_conv

self.InputProcess = InputProcess\_HLT(cpf\_conv, vtx\_conv)

dense\_clas\_dim\_full = [sum(lstm\_dim) + global\_dim] + dense\_clas\_dim

self.DenseClassifier = DenseClassifier(dense\_clas\_dim\_full)

self.global\_bn = torch.nn.BatchNorm1d(global\_dim, eps=0.001, momentum=0.6)

self.cpf\_lstm = torch.nn.LSTM(

input\_size=cpf\_conv[-1], hidden\_size=lstm\_dim[0], num\_layers=n\_layers\_lstm, batch\_first=True

)

self.vtx\_lstm = torch.nn.LSTM(

input\_size=vtx\_conv[-1], hidden\_size=lstm\_dim[1], num\_layers=n\_layers\_lstm, batch\_first=True

)

self.cpf\_bn = torch.nn.BatchNorm1d(lstm\_dim[0], eps=0.001, momentum=0.6)

self.vtx\_bn = torch.nn.BatchNorm1d(lstm\_dim[1], eps=0.001, momentum=0.6)

self.cpf\_dropout = nn.Dropout(0.1)

self.vtx\_dropout = nn.Dropout(0.1)

self.Linear = nn.Linear(100, len(self.classes))

def forward(self, inpt):

global\_features, cpf\_features, \_, vtx\_features = inpt[0], inpt[1], inpt[2], inpt[3]

global\_features = self.global\_bn(global\_features)

cpf, vtx = self.InputProcess(cpf\_features, vtx\_features)

cpf = self.cpf\_lstm(torch.flip(cpf, dims=[1]))[0][:, -1]

cpf = self.cpf\_dropout(self.cpf\_bn(cpf))

vtx = self.vtx\_lstm(torch.flip(vtx, dims=[1]))[0][:, -1]

vtx = self.vtx\_dropout(self.vtx\_bn(vtx))

fts = torch.cat((global\_features, cpf, vtx), dim=1)

fts = self.DenseClassifier(fts)

output = self.Linear(fts)

return output

Add the model to the model loader as well:

class ModelName:

...

DeepJetHLTwithGlobal = "DeepJetHLTwithGlobal"

def BTaggingModels(model: str = "", \*args, \*\*kwargs):

match model:

...

case ModelName.DeepJetHLTwithGlobal:

from utils.models.deepjet import DeepJetHLTwithGlobal

return DeepJetHLTwithGlobal(\*args, \*\*kwargs)

and train the model for 3 epochs:

law run TrainingTask --training-version tutorial\_training\_01 --dataset-version tutorial\_02 --config hlt\_run3\_withGlobal --model-name DeepJetHLTwithGlobal --epochs 3

Finally, you can evaluate the performance of your new model by running the ROCCurveTask . However, remember that you have to create a new test dataset with the new con?g ?le. You can do this by running the ROCCurveTask and

specifying the test ?lelist, which will automatically trigger the DatasetConstructorTask and InferenceTask as before:

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_02 --test-dataset-version tutorial\_test\_files\_02 --test-filelist test\_files.txt --config hlt\_run3\_withGlobal --model-

Note that you don't have to run the TrainingTask manually. Of course you can also directly run the ROCCurveTask for your new model, which will automatically trigger the DatasetConstructorTask , TrainingTask and InferenceTask

in the correct order.

And if you want, you can compare the performance of your new model with the other two models by extending the plotting script from Excercise 7.

NOTE: If you wanted to save some time, you could just have inherited from DeepJet and removed the npf features instead of adding the global features to the HLT model. This is left to an exercise to the reader ;)

10\. Create a custom classiXer (Advanced)

Tasks:

1. Create your own classi?er model that uses global features, the ?rst cpf and vtx candidate per jet from your dataset tutorial\_01 with the con?g hlt\_run3.yml .
1. De?ne a simple architecture for your model with 5 dense layers with 100 neurons each. The network should be able to classify the jets into the 3 classes b, c, uds.
1. Train the model using loss reweighting. You can also check out the learning rate and other law commands that can be useful for training.
1. Evaluate the performance of your new model. You will need to customize the way ROC curves are plotted as well.
1. (Optional) Compare your training to the prior DeepJetHLT trainings using the roc curve comparison script from the solution of Excercise 7.

Hint: Dataset and features

Use the hlt\_run3.yml dataset con?guration ?le (without adding extra global features). The global features are already de?ned in the con?g. Specify the features you want to use as inputs to your model. If you don't specify any features,

all features de?ned in the con?g will be used as inputs by default.

Hint: Number of candidates

For cpf and vtx candidates, only select the ?rst candidate per jet. You can do so by specifying n\_cpf\_candidates = 1 and n\_vtx\_candidates = 1 in model. You don't need to re-create the dataset for that.

Hint: Model implementation 1 - How to start

Create a new ?le in utils/models/ (e.g. simple\_hlt\_classifier.py ) and implement your model there.

De?ne your own model class, e.g. SimpleHLTClassi?er, and add it to the model loader as before.

Make sure to implement init and forward methods.

The forward method should take a tuple of inputs (global\_features, cpf\_features, vtx\_features) and extract only the ?rst candidate from cpf\_features and vtx\_features before concatenation.

Remember to apply any batch normalization or dropout as needed (optional).

Hint: Model implementation 2 - Inheritance

To ensure compatibility with the training framework, inherit from Classifier\_base in utils/models/base\_model.py . This base class provides useful methods and attributes for model training and evaluation.

You do not need to inherit from DeepJetHLT or other classes.

Hint: Model implementation 3 - Input dimensions

Unpack the inputs into these categories (note that the get\_inpt -function returns global\_features , cpf\_features , npf\_features , vtx\_features , and lost\_track\_features in this order). Concatenate the desired inputs into a

single feature vector.

Your model should take three inputs:

global\_features (shape: batch\_size x n\_global\_features)

cpf\_?rst\_candidate (shape: batch\_size x n\_cpf\_features)

vtx\_?rst\_candidate (shape: batch\_size x n\_vtx\_features)

NOTE: You will have to concatenate the features correctly in your model's forward function. Have a look at the shapes of the input tensors in the forward function to get a feeling of how they look like.

Hint: Model implementation 4 - Architecture

Pass the feature vector through 5 fully connected (dense) layers, each with 100 neurons.

Use non-linear activation functions (e.g. ReLU) after each dense layer.

The ?nal output layer should have 3 neurons (for the 3 classes), without activation (logits).

Use a suitable loss function like cross-entropy during training.

Hint: Model implementation 5 - Model skeleton

Here is a skeleton of how your model class could look like:

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from scipy.special import softmax

from utils.models.base\_model import Classifier\_base

class SimpleHLTClassifier(Classifier\_base):

classes = {

#...

}

\# You can define the features for your model here

def \_\_init\_\_(self, config, hidden\_dim=100, \*\*kwargs):

super().\_\_init\_\_(config, \*\*kwargs)

#self.num\_classes = ...

global\_dim, cpf\_dim, \_, vtx\_dim, \_ = self.all\_model\_features\_length()

self.input\_dim = global\_dim + cpf\_dim + vtx\_dim

self.fc1 = nn.Linear(self.input\_dim, hidden\_dim)

\# self.fc2 = ...

self.output\_layer = # nn.Linear...

self.bn = nn.BatchNorm1d(input\_dim)

self.dropout = nn.Dropout(0.1)

def forward(self, inpt):

\# ...

return output

Hint: Input shape mismatch

If you encounter an input shape mismatch error during training, check the shapes of your input tensors in the forward method. Ensure that you are correctly indexing to get the ?rst candidate for cpf and vtx features.

cpf\_features and vtx\_features have shape: [batch\_size, 1, n\_features] global\_features have shape: [batch\_size, n\_global\_features]

Hint: Model implementation 6 - Example of input concatenation

def forward(self, inpt):

global\_features, cpf\_features, \_, vtx\_features = inpt[0], inpt[1], inpt[2], inpt[3]

\# remove the dimension for number of candidates

\# cpf\_features and vtx\_features have shape: [batch\_size, 1, n\_features]

\# we want to extract the first candidate per jet

\# so we can simply index the second dimension with 0

cpf\_first = cpf\_features[:, 0, :] # shape: [1024, 26]

vtx\_first = vtx\_features[:, 0, :] # shape: [1024, 14]

x = torch.cat((global\_features, cpf\_first, vtx\_first), dim=1)

\# shape: [1024, 17+26+14=57]

\# Pass through dense layers ...

Hint: Training command

Did you add the model to the model loader? Yes? Perfect! You can now run a training with your custom model by specifying the model name:

law run TrainingTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --config hlt\_run3 --model-name SimpleHLTClassifier --epochs 3

If this is successful, this is a great indication that your implementation worked :) Then you can go on with evaluating the performance of your model.

Hint: Evaluate the performance 1 - Command and ROC curve error

Run a ROC curve task for your new training and compare it to the original DeepJetHLT model:

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --test-dataset-version tutorial\_test\_files\_01 --config hlt\_run3 --model-name SimpleHLTClassifier --epochs 3

You will see that the task InferenceTask runs successful but the ROCCurveTask fails afterwards. This happens because of a shape mismatch when plotting the ROC curves, since the default implementation of the roc curve

calculation assumes 6 output classes (b, bb, lep\_b, c, uds, g). However, your model only outputs 3 classes (b, c, uds).

To ?x this, copy the calculate\_roc\_list method from the base clfassi?cation model and modify it to only consider the 3 classes (b, c, uds). Please don't change the original method in the base class but simply overwrite the method

in your custom model class.

Hint: Evaluate the performance 2 - ModiFed calculate\_roc\_list method

Here is an example of how your modi?ed calculate\_roc\_list method could look like:

def calculate\_roc\_list(

self,

predictions,

truth,

):

if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:

predictions = softmax(predictions, axis=-1)

b\_jets = truth == 0

c\_jets = #...

l\_jets = #...

summed\_jets = b\_jets + c\_jets + l\_jets

b\_pred = predictions[:, 0]

c\_pred = predictions[:, #...

l\_pred = predictions[:, #...

with np.errstate(divide='ignore', invalid='ignore'):

\# Define the discriminators you want to plot ROC curves for

bvsl = np.where((b\_pred + l\_pred) > 0, (b\_pred) / (b\_pred + l\_pred), -1)

bvsc = # ...

cvsb = # ...

cvsl = # ...

bvsall = np.where(

(b\_pred + l\_pred + c\_pred) > 0, (b\_pred) / (b\_pred + l\_pred + c\_pred), -1

)

b\_veto = (truth != 0) & (summed\_jets != 0)

c\_veto = (truth != 1) & (summed\_jets != 0)

bc\_veto = (truth != 0) & (truth != 1) & (summed\_jets != 0)

l\_veto = (truth != 3) & (summed\_jets != 0)

no\_veto = np.ones(b\_veto.shape, dtype=bool)

labels = ["bvsl", "bvsc", "cvsb", "cvsl", "bvsall"]

discs = [bvsl, bvsc, cvsb, cvsl, bvsall]

vetos = [c\_veto, l\_veto, l\_veto, b\_veto, no\_veto]

truths = [b\_jets, b\_jets, c\_jets, c\_jets, b\_jets]

xlabels = [

"b-identification",

"b-identification",

"c-identification",

"c-identification",

"b-identification",

]

ylabels = ["light mis-id.", "c mis-id", "b mis-id.", "light mis-id.", "mis-id."]

return discs, truths, vetos, labels, xlabels, ylabels

Solution: Simple classiFer implementation

Here is a possible implementation of your custom classi?er model that uses global features, the ?rst cpf and vtx candidate per jet from your dataset tutorial\_01 with the con?g hlt\_run3.yml :

import torch

import torch.nn as nn

import torch.nn.functional as F

from utils.models.base\_model import Classifier\_base

import numpy as np

from scipy.special import softmax

class SimpleHLTClassifier(Classifier\_base):

n\_cpf\_candidates = 1

n\_vtx\_candidates = 1

classes = {

"b": ["label\_b", "label\_gbb", "label\_bb", "label\_leptonicb", "label\_leptonicbc"],

"c": ["label\_c", "label\_gcc", "label\_cc"],

"l": ["label\_ud", "label\_s"],

}

def \_\_init\_\_(self, config, hidden\_dim = 100, \*\*kwargs):

super().\_\_init\_\_(config, \*\*kwargs)

self.num\_classes = len(self.classes)

global\_dim, cpf\_dim, \_, vtx\_dim, \_ = self.all\_model\_features\_length()

input\_dim = global\_dim + cpf\_dim + vtx\_dim

self.fc1

self.fc2

self.fc3

self.fc4

self.fc5

\=

\=

\=

\=

\=

nn.Linear(input\_dim, hidden\_dim)

nn.Linear(hidden\_dim, hidden\_dim)

nn.Linear(hidden\_dim, hidden\_dim)

nn.Linear(hidden\_dim, hidden\_dim)

nn.Linear(hidden\_dim, hidden\_dim)

self.output\_layer = nn.Linear(hidden\_dim, self.num\_classes)

self.bn = nn.BatchNorm1d(input\_dim)

self.dropout = nn.Dropout(0.1)

def forward(self, inpt):

global\_features, cpf\_features, \_, vtx\_features = inpt[0], inpt[1], inpt[2], inpt[3]

cpf\_first = cpf\_features[:, 0, :]

vtx\_first = vtx\_features[:, 0, :]

\# shape: [1024, 26]

\# shape: [1024, 14]

x = torch.cat((global\_features, cpf\_first, vtx\_first), dim=1)

x = self.bn(x)

x

x

x

x

x

x

\=

\=

\=

\=

\=

\=

\# shape: [1024, 17+26+14=57]

F.relu(self.fc1(x))

self.dropout(x)

F.relu(self.fc2(x))

F.relu(self.fc3(x))

F.relu(self.fc4(x))

F.relu(self.fc5(x))

output = self.output\_layer(x)

return output

def calculate\_roc\_list(

self,

predictions,

truth,

):

if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:

predictions = softmax(predictions, axis=-1)

b\_jets = truth == 0

c\_jets = truth == 1

l\_jets = truth == 2

summed\_jets = b\_jets + c\_jets + l\_jets

b\_pred = predictions[:, 0]

c\_pred = predictions[:, 1]

l\_pred = predictions[:, 2]

with np.errstate(divide='ignore', invalid='ignore'):

bvsl = np.where((b\_pred + l\_pred) > 0, (b\_pred) / (b\_pred + l\_pred), -1)

bvsc = np.where((b\_pred + c\_pred) > 0, (b\_pred) / (b\_pred + c\_pred), -1)

cvsb = np.where((b\_pred + c\_pred) > 0, (c\_pred) / (b\_pred + c\_pred), -1)

cvsl = np.where((l\_pred + c\_pred) > 0, (c\_pred) / (l\_pred + c\_pred), -1)

bvsall = np.where(

(b\_pred + l\_pred + c\_pred) > 0, (b\_pred) / (b\_pred + l\_pred + c\_pred), -1

)

b\_veto = (truth != 0) & (summed\_jets != 0)

c\_veto = (truth != 1) & (summed\_jets != 0)

bc\_veto = (truth != 0) & (truth != 1) & (summed\_jets != 0)

l\_veto = (truth != 3) & (summed\_jets != 0)

no\_veto = np.ones(b\_veto.shape, dtype=bool)

labels = ["bvsl", "bvsc", "cvsb", "cvsl", "bvsall"]

discs = [bvsl, bvsc, cvsb, cvsl, bvsall]

vetos = [c\_veto, l\_veto, l\_veto, b\_veto, no\_veto]

truths = [b\_jets, b\_jets, c\_jets, c\_jets, b\_jets]

xlabels = [

"b-identification",

"b-identification",

"c-identification",

"c-identification",

"b-identification",

]

ylabels = ["light mis-id.", "c mis-id", "b mis-id.", "light mis-id.", "mis-id."]

return discs, truths, vetos, labels, xlabels, ylabels

Add the model to the model loader as well:

class ModelName:

...

SimpleHLTClassifier = "SimpleHLTClassifier"

def BTaggingModels(model: str = "", \*args, \*\*kwargs):

match model:

...

case ModelName.SimpleHLTClassifier:

from utils.models.simple\_hlt\_classifier import SimpleHLTClassifier

return SimpleHLTClassifier(\*args, \*\*kwargs)

Then run a training with your custom model by specifying the model name:

law run TrainingTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --config hlt\_run3 --model-name SimpleHLTClassifier --epochs 3

Now you can evaluate the performance of your model by running the ROCCurveTask :

law run ROCCurveTask --training-version tutorial\_training\_01 --dataset-version tutorial\_01 --test-dataset-version tutorial\_test\_files\_01 --config hlt\_run3 --model-name SimpleHLTClassifier --epochs 3

This should now run without errors and produce ROC curve plots for your custom model. Note the adapted ROC curve calculation method that only considers the 3 classes (b, c, uds).

You can now compare the performance of your new model with the other two models by extending the plotting script from Excercise 7 and you should see that your simple classi?er performs signi?cantly worse than the DeepJetHLT

models.

One last note: You might have noticed that there is already a DenseClassi?er model implemented in utils/models/helpers.py that has previously been used in the DeepJet and DeepJetHLT models. You of course just could use this

existing implementation instead of implementing your own classi?er from scratch :)

Previous

btvNano (originally PFNano)

Made with Material for MkDocs

Next

Home



