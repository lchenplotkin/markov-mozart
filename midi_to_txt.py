import time
from pprint import pprint as pp
from datetime import date
import pandas as pd
from scipy.stats import chi2
start_time = time.time()
from math import *
import os
from sklearn.preprocessing import normalize
import numpy as np
import pretty_midi
import matplotlib.pyplot as plt
import networkx as nx
from scipy import linalg
import random as rm
from midiutil.MidiFile import MIDIFile
#from prettymiditolist import *

from collections import defaultdict, Counter
from scipy.sparse import coo_matrix, csr_matrix, diags, dok_matrix, dia_matrix, eye
from scipy.sparse.linalg import inv, eigsh, eigs
import scipy.stats as sps
import csv
from mido import MidiFile
from pydub import AudioSegment
from pydub.generators import Sine
import warnings
from music21 import *
#warnings.filterwarnings("ignore")

np.set_printoptions(threshold=np.inf) #this will make sure the whole array gets rpinted

today = date.today()
dt_string = today.strftime("%b-%d-%Y")

number_of_notes = 12
rng= np.random.default_rng()

def song_to_disk(path, transpose = False):
    try:
        score = converter.parse(path)
    except:
        return [], '', path

    singer = score.parts[0]
    singer.show('midi')
    ognotes = singer.recurse().getElementsByClass(note.Note)

    notelist = []
    for thisNote in ognotes:
        pitch = thisNote.pitch.midi

        if transpose == True:
            pitch-=keyformatted

        notelist.append(pitch)

    print(len(set(notelist)))
    print(len(notelist))

    key = score.analyze('key')
    keyformatted = key.tonic.pitchClass

    if 'minor' in str(key):
        majormin='minor'
    else:
        majormin='major'

    splits = path.split('/')
    if len(splits)>1:
        pathname = splits[-2]+'/'+splits[-1]
    else:
        pathname = splits[-1]

    pathpath = pathname[:-4]
    print(pathpath)

    pathname = 'songtxt/' + pathpath + '.txt'
    with open(pathname, 'x') as f:
        f.write(str(notelist))

    print(pathname)
    return

song_to_disk('mozart_song_552_(c)iscenko.mid')

#sonatato_to_disk('sonatas/clementi/clementi_sonatine_36_4_3_(c)icking-archive.mid')

def dir_to_disk(directory, parent = True, transpose = True):
    for filename in os.scandir(directory):
        if filename.is_file():
            filename = str(filename.path)
            if filename.endswith('mid'):
                sonatato_to_disk(filename, transpose)

        #elif filename.is_dir():
         #   if 'beethoven' not in str(filename.path):
          #      dir_to_disk(filename, transpose)

    print('DONE WITH: ', directory)

dir_to_disk('quartets/schumann/')
dir_to_disk('quartets/beethoven/')
dir_to_disk('quartets/haydn/')
dir_to_disk('quartets/mozart/')
