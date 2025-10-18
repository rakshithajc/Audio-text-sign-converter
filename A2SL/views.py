from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.staticfiles import finders

import nltk
import os
from django.conf import settings
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ===== NLTK Setup =====
NLTK_DATA_DIR = os.path.join(settings.BASE_DIR, 'nltk_data')
if NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.append(NLTK_DATA_DIR)

nltk_resources = ['punkt', 'averaged_perceptron_tagger', 'wordnet', 'omw-1.4']
for res in nltk_resources:
    try:
        nltk.data.find(res)
    except LookupError:
        nltk.download(res, download_dir=NLTK_DATA_DIR)


# ===== Views =====

def home_view(request):
    return render(request, 'home.html')


def about_view(request):
    return render(request, 'about.html')


def contact_view(request):
    return render(request, 'contact.html')


@login_required(login_url="login")
def animation_view(request):
    if request.method == 'POST':
        text = request.POST.get('sen', '').strip()
        if not text:
            return render(request, 'animation.html', {'error': "Please enter some text."})

        # Tokenize & POS tag
        words = word_tokenize(text.lower())
        tagged = nltk.pos_tag(words)

        # Detect tense
        tense = {
            "future": len([w for w, p in tagged if p == "MD"]),
            "present": len([w for w, p in tagged if p in ["VBP", "VBZ", "VBG"]]),
            "past": len([w for w, p in tagged if p in ["VBD", "VBN"]]),
            "present_continuous": len([w for w, p in tagged if p == "VBG"])
        }

        # Stopwords & lemmatization
        stop_words = set([
            "mightn't",'to','re', 'wasn', 'wouldn', 'be', 'has', 'that', 'does',
            'shouldn', 'do', "you've",'off', 'for', "didn't", 'm', 'ain', 'haven',
            "weren't", 'are', "she's", "wasn't", 'its', "haven't", "wouldn't",
            'don', 'weren', 's', "you'd", "don't", 'doesn', "hadn't", 'is', 'was',
            "that'll", "should've", 'a', 'then', 'the', 'mustn', 'i', 'nor', 'as',
            "it's", "needn't", 'd', 'am', 'have', 'hasn', 'o', "aren't", "you'll",
            "couldn't", "you're", "mustn't", 'didn', "doesn't", 'll', 'an', 'hadn',
            'whom', 'y', "hasn't", 'itself', 'couldn', 'needn', "shan't", 'isn',
            'been', 'such', 'shan', "shouldn't", 'aren', 'being', 'were', 'did',
            'ma', 't', 'having', 'mightn', 've', "isn't", "won't"
        ])
        lr = WordNetLemmatizer()
        filtered_text = []
        filtered_tagged = []

        for w, p in zip(words, tagged):
            if w not in stop_words:
                if p[1] in ['VBG', 'VBD', 'VBZ', 'VBN', 'NN']:
                    w_lemma = lr.lemmatize(w, pos='v')
                elif p[1] in ['JJ', 'JJR', 'JJS', 'RBR', 'RBS']:
                    w_lemma = lr.lemmatize(w, pos='a')
                else:
                    w_lemma = lr.lemmatize(w)
                filtered_text.append(w_lemma)
                filtered_tagged.append((w_lemma, p[1]))

        # ===== ISL SOV restructuring =====
        subject = None
        verb = None
        obj = []
        others = []

        # Identify subject, verb, object
        for w, p in filtered_tagged:
            if p.startswith('PRP') or p.startswith('NN'):  # pronoun/noun as subject
                if subject is None:
                    subject = w
                else:
                    obj.append(w)
            elif p.startswith('VB'):  # verb
                if verb is None:
                    verb = w
                else:
                    others.append(w)
            else:
                others.append(w)

        # Construct ISL order: Subject + Object(s) + Verb
        words_ordered = []
        if subject:
            words_ordered.append('Me' if subject.lower() == 'i' else subject)
        words_ordered.extend(obj + others)
        if verb:
            words_ordered.append(verb)

        # Add tense marker
        probable_tense = max(tense, key=tense.get)
        if probable_tense == "past" and tense["past"] >= 1:
            words_ordered = ["Before"] + words_ordered
        elif probable_tense == "future" and tense["future"] >= 1 and "Will" not in words_ordered:
            words_ordered = ["Will"] + words_ordered
        elif probable_tense == "present" and tense["present_continuous"] >= 1:
            words_ordered = ["Now"] + words_ordered

        # Map words to animations or split into letters if not found
        final_words = []
        for w in words_ordered:
            path = f"{w}.mp4"
            if finders.find(path):
                final_words.append(w)
            else:
                final_words.extend(list(w))

        return render(request, 'animation.html', {'words': final_words, 'text': text})

    else:
        return render(request, 'animation.html')


def signup_view(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('animation')
    else:
        form = UserCreationForm()
    return render(request, 'signup.html', {'form': form})


def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect(request.POST.get('next') or 'animation')
    else:
        form = AuthenticationForm()
    return render(request, 'login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('home')
