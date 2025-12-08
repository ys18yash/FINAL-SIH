import speech_recognition as sr
import numpy as np
import matplotlib.pyplot as plt
from easygui import *
import os
from PIL import Image, ImageTk
from itertools import count
import tkinter as tk
import string

def func():
    r = sr.Recognizer()

    isl_gif = ['all', 'hello', 'bye', 'address', 'agra', 'ahemdabad', 'april', 'assam',
               'august', 'australia', 'badoda', 'banana', 'banaras', 'banglore', 'bihar',
               'bridge', 'cat', 'chandigarh', 'chennai', 'christmas', 'church', 'clinic',
               'coconut', 'crocodile', 'dasara', 'deaf', 'december', 'deer', 'delhi',
               'dollar', 'duck', 'febuary', 'friday', 'fruits', 'glass', 'grapes', 'gujrat',
               'hindu', 'hyderabad', 'india', 'january', 'jesus', 'job', 'july', 'karnataka',
               'kerala', 'krishna', 'litre', 'mango', 'may', 'mile', 'monday', 'mumbai',
               'museum', 'muslim', 'nagpur', 'october', 'orange', 'pakistan', 'pass',
               'police station', 'post office', 'pune', 'punjab', 'rajasthan', 'ram',
               'restaurant', 'saturday', 'september', 'shop', 'sleep', 'southafrica',
               'story', 'sunday', 'tamil nadu', 'temperature', 'temple', 'thursday',
               'toilet', 'tomato', 'town', 'tuesday', 'usa', 'village', 'voice',
               'wednesday', 'weight',
               'please wait for sometime', 'what is your mobile number',
               'what are you doing', 'are you busy']  # keep / extend as you like

    letters = list('abcdefghijklmnopqrstuvwxyz')

    # ----------- Mic capture -----------
    with sr.Microphone() as source:
        print("Say something...")
        r.adjust_for_ambient_noise(source, duration=1)
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio, language="en-IN")
        print("Heard:", text)
    except Exception as e:
        print("Could not listen:", e)
        return

    # clean text
    for c in string.punctuation:
        text = text.replace(c, "")
    text = text.lower().strip()

    if not text:
        return
    if text == "goodbye":
        print("Time to say goodbye")
        return

    # ----------- helpers -----------

    class ImageLabel(tk.Label):
        """Label that can play animated GIFs."""
        def load(self, im):
            if isinstance(im, str):
                im = Image.open(im)
            self.loc = 0
            self.frames = []
            try:
                for i in count(1):
                    self.frames.append(ImageTk.PhotoImage(im.copy()))
                    im.seek(i)
            except EOFError:
                pass
            self.delay = im.info.get('duration', 100)
            if len(self.frames) == 1:
                self.config(image=self.frames[0])
            else:
                self.next_frame()

        def next_frame(self):
            if self.frames:
                self.loc = (self.loc + 1) % len(self.frames)
                self.config(image=self.frames[self.loc])
                self.after(self.delay, self.next_frame)

    def show_isl_gif(word):
        gif_path = os.path.join("ISL_Gifs", f"{word}.gif")
        root = tk.Tk()
        root.title(word)
        if os.path.exists(gif_path):
            lbl = ImageLabel(root)
            lbl.pack()
            lbl.load(gif_path)
        else:
            tk.Label(root, text=f"GIF not found: {gif_path}").pack()
        root.mainloop()

    def show_letter_image(ch):
        img_path = os.path.join("letters", f"{ch}.jpg")
        if os.path.exists(img_path):
            img = Image.open(img_path)
            img_np = np.asarray(img)
            plt.imshow(img_np)
            plt.axis("off")
            plt.draw()
            plt.pause(0.6)

    # ----------- word‑level mapping -----------

    words = text.split()

    for word in words:
        # if you have a GIF for this word
        if word in isl_gif:
            show_isl_gif(word)
        else:
            # finger‑spell this word
            for ch in word:
                if ch in letters:
                    show_letter_image(ch)

    plt.close()

# ---------------- main EasyGUI loop ----------------

while True:
    image = "signlang.png"
    msg = "HEARING IMPAIRMENT ASSISTANT"
    choices = ["Live Voice", "All Done!"]
    reply = buttonbox(msg, image=image, choices=choices)
    if reply == choices[0]:
        func()
    else:
        break
