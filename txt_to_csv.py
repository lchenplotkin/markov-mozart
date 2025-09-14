from scipy.stats import linregress
import re
from matplotlib.ticker import MaxNLocator
from scipy.optimize import least_squares
from scipy.optimize import curve_fit
from matplotlib.lines import Line2D
#from makefigs import *
from measures import *
import itertools
import scipy.stats as sps
from sklearn.preprocessing import normalize
import ast
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.sparse import csr_matrix, lil_matrix,dok_matrix, save_npz, load_npz
import matplotlib.pyplot as plt
import pandas as pd
import csv
import os
import sys
import numpy as np
from typing import List, Union
from collections import Counter
from math import *
np.set_printoptions(threshold=sys.maxsize)

def D_total_variation(P,Q):
    D_tv = 0
    for p, q in zip(P,Q):
        D_tv += abs(p-q)

    D_tv = D_tv/2

    return D_tv

def D_tv(A, B):
    D = 0
    for P,Q in zip(A,B):
        D += D_total_variation(P,Q)

    D = D/A.size

    return D



def extract_base_and_chunknum(filename):
    # Match base name and chunk number
    match = re.match(r"(.*?)(\d+)(?=\D*$)", filename.replace(".txt", ""))
    if match:
        base_name = match.group(1)
        chunk_num = int(match.group(2))  # Convert chunk number to integer for sorting
        return base_name, chunk_num
    return None, None  # If no chunk number found

def exp_decay(t, A, lambda_):
    return A * np.exp(-lambda_ * t)

# Define a robust loss function (Huber loss)
def robust_fit(params, t, y):
    A, lambda_ = params
    return exp_decay(t, A, lambda_) -y

# Function to fit exponential decay to a trial sequence
def fit_exponential_decay(t, y):
    # p0: initial guess for A and lambda (Amplitude, Decay constant)

    result = least_squares(robust_fit, x0=[y[0], 0.1], args=(t, y), loss='huber')

    # Extract the fitted parameters
    A_fitted, lambda_fitted = result.x

    return A_fitted, lambda_fitted

    #popt, pcov = curve_fit(exp_decay, t, y, p0=[y[0], 0.1], bounds = ([0,0],[np.inf,]))
    #return popt, pcov  # Returns parameters [A, lambda] and covariance

# Calculate R-squared (R²) for the fit
def calculate_r_squared(t, y, popt):
    residuals = y - exp_decay(t, *popt)  # Difference between observed and predicted values
    ss_res = np.sum(residuals**2)  # Residual sum of squares
    ss_tot = np.sum((y - np.mean(y))**2)  # Total sum of squares
    r_squared = 1 - (ss_res / ss_tot)  # R-squared formula
    return r_squared

# Calculate RMSE for the fit
def calculate_rmse(t, y, popt):
    residuals = y - exp_decay(t, *popt)
    rmse = np.sqrt(np.mean(residuals**2))  # Root mean squared error
    return rmse
def divide_chunks(L, n):
    if n == -1:
        return [L]
    else:
        for i in range(0, len(L), n):
            yield L[i:i +n]

numchunks = 1500

def txt_to_chunks(path, chunksize):
    with open(path, 'r') as file:
        data = file.read()

    notelist = ast.literal_eval(data)
    chunklists = list(divide_chunks(notelist, chunksize))
    chunklists.pop(-1)

    return chunklists, path


def mutual_lag(x_series, maxlag):
    I_list = []
    U_list = []
    S_list= []
    Sx_list = []

    for tau in range(1, maxlag + 1):
        stop = len(x_series) - tau
        Y = x_series[tau:]  # lagged
        X = x_series[:stop]  # unlagged

        Sx,S= conditional_entropy(Y, X)
        U, I = theils_u(Y,X) #ORDER MAY SEEM REVERSED, but this is correct. We are calculating U(Y|X), meanign that we already KNOW X.
        U_list.append(U)
        I_list.append(I)
        S_list.append(S)
        Sx_list.append(Sx)

    return Sx_list,S_list,I_list,U_list

def markov(rootlist, k, countzeros = False):
    n = 12

    sparse = dok_matrix((n**k,n**k))

    for i in range(len(rootlist)-k):
        qualroot1 =(rootlist)[i]*(n**(k-1))
        qualroot2 =(rootlist)[i+1]*(n**(k-1))

        for j in range(1,k):
            qualroot1 +=(rootlist)[i+j]*(n**(k-j-1))
            qualroot2 +=(rootlist)[i+j+1]*(n**(k-j-1))

        sparse[qualroot1,qualroot2]+=1


    fullmatrix = csr_matrix(normalize(sparse, norm = 'l1', axis=1))
    return fullmatrix

def likehood(A, orderlist, k, maxk):
    LL=0

    A = csr_matrix(A)
    P = A.count_nonzero()
    logA = A
    logA.data = np.log(A.data)
    i=0
    orderlist = orderlist[maxk-k:]
    N = len(orderlist)

    n = 12

    COUNT=0
    for i in range(N-k): #say maxk-k to ignore some notes to have equal number of transitions
        pitch1 = orderlist[i]*n**(k-1)
        pitch2 = orderlist[i+1]*n**(k-1)
        for j in range(1, k):
            pitch1+=orderlist[i+j]*n**(k-j-1)
            pitch2+=orderlist[i+j+1]*n**(k-j-1)

        LL += logA[pitch1,pitch2]
        COUNT+=1

    #print(COUNT)

    BIC = -2*LL + P*(np.log(COUNT))

    return LL, BIC

def directorytocsv(directory,outdir, maxlag, chunksize =-1, to_df = False):
    k = maxlag
    headers = ['path','chunknum','length','LLR','BIC1-BIC2','I1_over_I2','decay_constant','LL1', 'LL2', 'BIC1','BIC2','LL_result', 'BIC_result','dist_list','Sx_list','S_list','I_list', 'U_list', 'D_arr1']
    rowlist = [headers]
    # Directory to scan (replace with your actual directory path)
    directory_path = directory

    # Dictionary to store grouped files by base name
    grouped_files = defaultdict(list)

    # Iterate over the files in the directory
    for entry in os.scandir(directory_path):
        if entry.is_file():  # Only process files (not directories)
            base_name, chunk_num = extract_base_and_chunknum(entry.name)

            if base_name:  # If the file has a valid base name and chunk number
                # Group the files by their base name
                grouped_files[base_name].append((entry.path, chunk_num))

    # Now process each group of files (files that share the same base name)
    for base_name, files in grouped_files.items():
        m1_list = []
        m2_list = []
        # Sort the files by chunk number
        files.sort(key=lambda x: x[1])  # Sorting by the second element of the tuple (chunk_num)

        # List to store content for each file in this group
        group_content = []

        # Read the files in order of their chunk number and store the content as strings
        for file_path, _ in files:
            if file_path.endswith('txt'):
                with open(file_path, 'r') as file:
                    try:
                        group_content.append(ast.literal_eval(file.read()))  # Append the content of each file as a string
                    except:
                        print(file_path)
            else:
                continue

        notelists, pathname = group_content,base_name

        if notelists != []:
            chunknum=0
            minirowlist = []
            for data in notelists:
                distance_list = []
                finalseq = data
                for tau in range(maxlag):
                    distance = 0
                    seq2 = finalseq[tau:]
                    seq1 = finalseq[:-tau]

                    for i in range(len(finalseq)-maxlag):
                        distance += min(abs(12+finalseq[i]-finalseq[i+tau]),abs(finalseq[i]-finalseq[i+tau]-12),abs(finalseq[i]-finalseq[i+tau]))

                    distance = distance/(len(finalseq)-maxlag)
                    distance_list.append(distance)


                chunknum+=1
                Sx_list, S_list, I_list, U_list = mutual_lag(data,maxlag)

                _, decay_const = fit_exponential_decay(range(len(I_list)),I_list)

                m1= markov(data, 1)
                m2 = markov(data, 2)

                I_1 = I_list[0]
                I_2 = I_list[1]

                I_ratio = I_1/I_2

                m1_list.append(m1)
                m2_list.append(m2)

                LL1, BIC1 = likehood(m1, data, 1, 2)
                LL2, BIC2 = likehood(m2, data, 2, 2)

                delta_BIC = BIC1-BIC2
                LLR = -2*(LL1-LL2)

                if BIC2<BIC1:
                    BIC_result = 2
                else:
                    BIC_result = 1

                if LLR>1542.6:
                    LL_result=2
                else:
                    LL_result=1


                thename = 'sonata_no_'+str(pathname)
                row = [thename, chunknum, len(data),LLR,delta_BIC,I_ratio,decay_const,LL1, LL2, BIC1, BIC2,LL_result,BIC_result, distance_list, Sx_list, S_list, I_list, U_list]
                minirowlist.append(row)

                save_npz('m1/' + thename+"_MOVEMENT_" + str(chunknum)+".npz", m1)
                #your_matrix_back = sparse.load_npz("yourmatrix.npz")
                save_npz('m2/' + thename+"_MOVEMENT_" + str(chunknum)+".npz", m2)

            N = len(notelists)
            '''
            D_arr = np.zeros((N, N))

            i = 0
            for model1 in m1_list:
                model1 = model1.toarray()
                j=0
                for model2 in m1_list:
                    model2 = model2.toarray()
                    entry = D_tv(model1, model2)
                    D_arr[i,j] = entry
                    j+=1

                i+=1

            D_arr = D_arr.tolist()

            for rowind in range(len(minirowlist)):
                minirowlist[rowind].append(D_arr)
            '''



            rowlist.extend(minirowlist)

    with open(outdir, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter = ',')
        for row in rowlist:
            writer.writerow(row)

    if to_df == False:
        return rowlist
    else:
        rowlist.pop(0)
        df = pd.DataFrame(rowlist, columns = headers)
        return df

numlags = 10
chunksize = 1000
#chunksize = 1000
chunksize = -1

write = ''
write = 'parts'

mozart_sonatas = directorytocsv('sonata_txts/mozart','csvs/mozart_sonatas.csv',numlags,chunksize,False)
beethoven_sonatas = directorytocsv('sonata_txts/beethoven','csvs/beethoven_sonatas.csv',numlags,chunksize,False)
haydn_sonatas = directorytocsv('sonata_txts/haydn','csvs/haydn_sonatas.csv',numlags,chunksize,False)
schubert_sonatas = directorytocsv('sonata_txts/schubert','csvs/schubert_sonatas.csv',numlags,chunksize,False)

mozart_quartets = directorytocsv('quartet_txts/mozart','csvs/mozart_quartets.csv',numlags,chunksize,False)
beethoven_quartets = directorytocsv('quartet_txts/beethoven','csvs/beethoven_quartets.csv',numlags,chunksize,False)
haydn_quartets = directorytocsv('quartet_txts/haydn','csvs/haydn_quartets.csv',numlags,chunksize,False)


'''
mozart = pd.read_csv('newcsvs/mozart.csv')
haydn = pd.read_csv('newcsvs/haydn.csv')
beethoven = pd.read_csv('newcsvs/beethoven.csv')
schubert = pd.read_csv('newcsvs/schubert.csv')

#write = 'quarts'
if write != 'quarts':
    fig, axes = plt.subplots(4, 1, figsize = (10,6), sharex = True)
    axes = axes.flatten()
    composers = [mozart, beethoven, haydn, schubert]
    names = ['Mozart','Beethoven','Haydn','Schubert']
else:
    fig, axes = plt.subplots(3, 1, figsize = (10,6), sharex = True)
    axes = axes.flatten()
    composers = [mozart, beethoven, haydn]
    names = ['Mozart','Beethoven','Haydn']


big_deltas = []
big_lengths = []
i=0
sns.set(style="white", palette="muted")
colors = sns.color_palette(n_colors = 4)


# Ensure i starts from 0
i = 0

# Loop through each composer and plot the data

stat = 'I_list' #EDIT TO CHANGE METHOD OF COMPARISON
#stat = 'U_list' #EDIT TO CHANGE METHOD OF COMPARISON
num_lags = 10
compnames = ['Mozart', 'Haydn', 'Beethoven', 'Schubert']
composers = [mozart, haydn, beethoven, schubert]





compnum=0
for composer, compname in zip(composers, compnames):
    paths = composer['path'].tolist()

    #chunks = composer['chunknum'].tolist()
    distances = composer['dist_list'].tolist()
    BIC1s = composer['BIC1'].tolist()
    BIC2s = composer['BIC2'].tolist()




    pieces = list(set(paths))
    pieces.sort()
    numfigs = len(pieces) + 1
    dim = ceil(sqrt(numfigs))
    size = dim*1.5

    deltas = []
    pathnames = []
    colors = []
    colorscheme = sns.color_palette("bright",4)
    colorscheme2 = sns.color_palette("dark", 4)
    prevpath = ''
    #plt.xticks([])
    #locs, labels = plt.xticks()
    prev = 0
    j = 0
    #plt.axvline(x=len(toplot), color = 'black')
    #toplot.append(None)
    #fig, axes = plt.subplots(dim, dim, figsize = (size, size), sharey = True)
    fig = plt.figure(figsize = (size,size))
    #axes = axes.flatten()
    #plt.subplots_adjust(wspace=0, hspace=0)


    toplot = {path: [] for path in pieces}  # Dictionary to store deltas for each path

    deltas = []

    for BIC1, BIC2 in zip(BIC1s, BIC2s):
        deltas.append(BIC1-BIC2)


    bot = floor(min(deltas) / 100) * 100
    top = ceil(max(deltas) / 100) * 100

    bot = floor(min(deltas))
    top = ceil(max(deltas))

    # Loop through each unique path and plot once per path
    for axnum, path in enumerate(pieces):
        # Get all data for this specific path
        path_data = composer[composer['path'] == path]
        chunks_for_path = path_data['chunknum'].tolist()
        BIC1s_for_path = path_data['BIC1'].tolist()
        BIC2s_for_path = path_data['BIC2'].tolist()

        deltas_for_path = [BIC1 - BIC2 for BIC1, BIC2 in zip(BIC1s_for_path, BIC2s_for_path)]

        # Create subplot (one for each unique path)
        ax = fig.add_subplot(dim, dim, axnum + 1)  # Subplot position (1-based index)


        # Plot connecting lines between consecutive chunks (if applicable)
        if len(deltas_for_path) > 1:
            ax.plot(chunks_for_path, deltas_for_path,alpha=1.0, lw=1.5, color=colorscheme2[compnum])  # Use first color for lines

        # Plot the delta values for this path (all chunks in this path)
        ax.scatter(chunks_for_path, deltas_for_path, alpha =1.0,color=colorscheme[compnum])

        toplot[path] = deltas_for_path  # Store the deltas for this path

        # Add text and labels
        ax.text(0.5, 0.9, path, horizontalalignment='center', transform=ax.transAxes)

        # Adjust y-axis limits and ticks for the first subplot
        ax.set_ylim((bot, top))
        ax.set_xticks([])  # Hide x-axis ticks for other subplots
        ax.set_xlabel('')

        ax.margins(0.2)

        if axnum== len(pieces)-1:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune = 'both',min_n_ticks=5))
            ticks = ax.get_yticks()

        ax.set_ylabel('')
        ax.set_yticks([])  # Hide y-axis ticks for other subplots

    num_ticks = 4
    num_ticks+=1
    step = (top - bot) / num_ticks
    step = (top-bot-step)/num_ticks

    #ticks = np.arange(bot+step, top-step, step)
    #ticks = ticks[1:]
    #ticks = ticks[:-1]
    ax.set_yticks(ticks)
    ax.yaxis.set_label_position('right')
    ax.set_ylabel(r'$\Delta BIC$', labelpad = 13, fontsize=10, rotation = 270)
    ax.tick_params(axis = 'y', labelsize = 8, labelright = True, labelleft = False)
    ax.tick_params(axis = 'y', left = False, right = True)
    ax.set_xticks([])
    #ax.set_xlabel('Notes played', fontsize=10)
    #ax.xaxis.set_label_position('top')  # Place x-axis label above

    plt.tight_layout()
    fig.suptitle(compname + ' sonatas')
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    plt.show()
    compnum+=1
#    plt.show()


    #y_ticks = ax.get_yticks()
    #ax.set_yticks([y_ticks[0], y_ticks[-1]])  # Show only the last y-tick






    #plt.tick_params(axis='both', labelsize=10)

    # Increment index to move to the next subplot
    i += 1


# Show the plot

mozart = pd.read_csv('newcsvs/mozartROOTS' + '.csv')
haydn = pd.read_csv('newcsvs/haydn' + '.csv')
beethoven = pd.read_csv('newcsvs/mozart' + '.csv')
schubert = pd.read_csv('newcsvs/schubert' + '.csv')

vibrant_colors = ['#ff6347', '#4682b4', '#32cd32', '#ffd700']

latex_table = """
\\begin{table}[h!]
    \\centering
    \\begin{tabular}{l|c c c c|}
        Comparison & Mozart & Haydn & Beethoven\\\\
        \\hline
"""

alpha = 0.05
names = ['Mozart', 'Haydn', 'Beethoven', 'Schubert']
composers = [mozart, haydn, beethoven, schubert]
for composer in composers:
    composer.sort_values(by='path')
#names = ['Mozart', 'Haydn', 'Beethoven']
#composers = [mozart, haydn, beethoven]

def tester(composer,col='I_list',k1=1,k2=2,method = 'ratio'):
    arr = composer[col].tolist()
    arr = np.array(arr)
    #arr = arr.T

    distribution = []

    for row in arr:
        print(row)
        row = eval(row)
        if method == 'diff':
            to_append = row[k1-1] - row[k2-1]
        if method == 'ratio':
            to_append = row[k1-1] / (row[k2-1])
        distribution.append(to_append)

    return np.array(distribution)

for composer, name in zip(composers, names):
    row = f"    {name} &"
    print(name)
    print(np.mean(tester(composer)))
    print(np.std(tester(composer)))

    for composer2, name2 in zip(composers, names):
        if name2!=name:
            comp = tester(composer)
            comp2  = tester(composer2)

            t_stat, p_val = sps.ttest_ind(comp, comp2)
            if p_val <= 0.05:
                significance = f"\\textbf{{{t_stat:.2f}}}"  # Bold if significant
            else:
                significance = f"{t_stat:.2f}"  # Regular if not significant
            row+= significance
            row += ' & '
        else:
            row+=  ' - &'
    latex_table += row[:-1] + " \\\\ \n"  # Remove last '&' and end row

#for composer, name in zip([haydn, schubert, beethoven,mozart], ['Haydn','Schubert','Beethoven','Mozart']): #violin],['Schubert', 'Beethoven','Mozart','Mozart (violin)']):
 #   print(name)

# Close the table
latex_table += """
    \\end{tabular}
    \\caption{p-values from pairwise comparisons of composers.}
    \\label{tab:t_tests_composers}
\\end{table}
"""

with open("t_tests_composers_AA.tex", "w") as f:
    f.write(latex_table)

print("LaTeX table with bolded significant results has been written to 't_tests_composers_AA.tex'")
'''
