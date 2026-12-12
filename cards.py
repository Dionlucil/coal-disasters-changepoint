import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards", exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"
SRC="Data: Jarrett (1979), coal mining explosions in Great Britain, R package boot"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
ev=pd.read_csv("data/coal.csv"); years=np.arange(1851,1963)
y=np.bincount(np.floor(ev.date).astype(int)-1851,minlength=112)
P=pd.read_csv("results_tau_posterior.csv"); R=pd.read_csv("results_rates.csv",index_col=0)

f=card(1,"When did British coal mine\nexplosions slow down?","Did the yearly rate change at one point, and how sure can we be of the year?")
for x,big,small in [(65,"191","explosions that killed\nten or more people"),(385,"112 years","1851 to 1962,\ncounted per year"),(735,"1 question","one step change in\nthe rate, and when")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.1,0.2,0.84,0.3]); a.bar(years,y,color=NAVY,width=.85)
a.set_ylabel("explosions per year",fontsize=13); a.set_xlim(1849,1964)
T(f,65,975,"Mean 1.71 a year, variance 2.70: too spread out for one Poisson rate.",17)
save(f,"card1_question")

f=card(2,"Method and equations","A Poisson changepoint model with conjugate priors, solved exactly.")
def H(y_,s_): T(f,65,y_,s_,19.5,OR,"bold")
H(255,"Model"); T(f,65,320,r"$y_t\sim\mathrm{Poisson}(\lambda_1)\ \ (t<\tau),\qquad y_t\sim\mathrm{Poisson}(\lambda_2)\ \ (t\geq\tau)$",22)
H(400,"Priors"); T(f,65,465,r"$\lambda_1,\lambda_2\sim\mathrm{Gamma}(a,b),\qquad \tau\sim\mathrm{Uniform}\{2,\dots,n\}$",22)
H(545,"Rates integrate out, so the changepoint posterior is exact"); T(f,65,620,r"$p(\tau\mid y)\propto\frac{\Gamma(a+S_1)}{(b+k_1)^{a+S_1}}\cdot\frac{\Gamma(a+S_2)}{(b+k_2)^{a+S_2}}$",25)
H(715,"Evidence for a change"); T(f,65,780,r"$\mathrm{BF}_{10}=p(y\mid \mathrm{one\ step})\ /\ p(y\mid \mathrm{no\ change})$",22)
T(f,65,890,"S and k are the event count and number of years in each segment.\nChecked with a likelihood ratio test (2,000 simulated null series),\nfour different priors and a Gibbs sampler.",17)
save(f,"card2_equations")

f=card(3,"The rate drops around 1890,\nbut no single year is certain.","Top: yearly counts and the two estimated rates. Bottom: posterior of the year.")
lam=pd.Series(np.where(years<1892,0,0))
a1=axes(f,[0.1,0.53,0.84,0.27]); a1.bar(years,y,color="#c7cedb",width=.85)
l1=R.loc["lambda_1 (before)","mean"]; l2=R.loc["lambda_2 (after)","mean"]
a1.hlines(l1,1851,1891.5,color=OR,lw=3); a1.hlines(l2,1891.5,1962,color=OR,lw=3)
a1.text(1853,5.4,f"about {l1:.2f} a year",color=OR,fontsize=14,fontweight="bold"); a1.text(1925,2.4,f"about {l2:.2f} a year",color=OR,fontsize=14,fontweight="bold")
a1.set_ylabel("explosions",fontsize=13); a1.set_xlim(1849,1964)
a2=axes(f,[0.1,0.2,0.84,0.25]); a2.bar(P.iloc[:,0],P.posterior,color=NAVY,width=.85)
a2.set_xlim(1849,1964); a2.set_ylabel("posterior probability",fontsize=13); a2.set_xlabel("first year of the lower rate",fontsize=13)
T(f,65,975,"Most likely 1892 (0.245), then 1891 (0.185) and 1890 (0.143).",17)
save(f,"card3_chart")

f=card(4,"Results","A clear step down in the rate, timed to within a few years.")
rows=[("Rate before the change",f"{l1:.2f} a year (2.54 to 3.65)"),("Rate after the change",f"{l2:.2f} a year (0.71 to 1.16)"),("Ratio before / after","3.4 (2.5 to 4.5)"),("Most likely first year of lower rate","1892, P = 0.245"),("95% set for that year","9 years, 1887 to 1897"),("log10 Bayes factor, step vs none","12.2 to 12.8 over 4 priors")]
for i,(lab,v) in enumerate(rows):
    y_=275+55*i; T(f,65,y_,lab,18.5); T(f,1015,y_,v,19.5,NAVY,"bold","right")
T(f,65,640,"One rate does not fit (dispersion 175.5 on 111 df). Split at 1892,\nneither part is overdispersed, and a Gibbs sampler matches the\nexact posterior to within 0.005.",17.5,OR,"bold")
T(f,65,800,"Limits: one step only, yearly bins, explosions with 10+ deaths only.\nThe model does not test any cause for the drop.",16,GREY)
T(f,65,920,"github.com/Dionlucil/coal-disasters-changepoint",24,NAVY,"bold")
save(f,"card4_results")
print("ok")
