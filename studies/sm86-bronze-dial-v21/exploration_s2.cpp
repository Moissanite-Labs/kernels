// Structure search before the freeze, on the 36 training rows only (train.txt held nothing else). Kept for the record; not part of r4.sh.
#include <bits/stdc++.h>
#include <thread>
using namespace std;
struct I{char c;int st,wb,rb,mask,k;};
struct Row{string n,b,o;double T;vector<I> v;};
vector<Row> R;
enum{OCC,LDS,LAT,GAP,PD,WIN,MU,FG,WAKE,NP};
const char*nm[]={"occ","lds","lat","gap","pd","win","mu","fg","wake"};
// H=1 head-of-line ordering. PM: 0 none, 1 LDS delays every copy in flight, 2 only copies landing within win, 3 only the oldest pending copies chain (fill server pushed)
int H,PM;
double sim(const vector<I>&v,const double*p){
  double t=0,head=0,gfree=0,lfree=0; double rel[8]={0}; static thread_local vector<double> D,F; static thread_local vector<int> g; D.clear();F.clear();g.clear(); int done=0; double fmax=0;
  for(auto&i:v){
    for(int b=0;b<6;b++) if(i.mask>>b&1) t=max(t,rel[b]);
    if(i.c=='Q'){int j=(int)g.size()-i.k-1; if(j>=0){ while(done<g[j]) fmax=max(fmax,F[done++]); if(fmax>t) t=fmax+p[WAKE]; }}
    else if(i.c=='G'){
      double s=max(t,gfree); if(H) s=max(s,head); gfree=s+p[GAP]; if(H) head=s; 
      double q=0; if(p[MU]>0) for(int k=(int)F.size()-1;k>=done;k--) if(F[k]>s) q++;
      double f=s+p[LAT]+p[MU]*q; if(!F.empty()) f=max(f,F.back()+p[FG]); D.push_back(s);F.push_back(f); rel[i.rb]=max(rel[i.rb],s);
    } else if(i.c=='S'){
      double s=max(t,lfree); if(H) s=max(s,head); lfree=s+p[OCC]; if(H) head=s; rel[i.wb]=max(rel[i.wb],s+p[OCC]+p[LDS]);
      if(PM==1){ for(int k=(int)F.size()-1;k>=done;k--) if(F[k]>s&&D[k]<=s) F[k]+=p[PD]; }
      else if(PM==2){ for(int k=(int)F.size()-1;k>=done;k--) if(F[k]>s&&F[k]-p[WIN]<s) F[k]+=p[PD]; }
      else if(PM==3){ bool on=false; for(int k=done;k<(int)F.size();k++) if(F[k]>s){ if(!on&&F[k]-p[WIN]<s) on=true; if(on&&k&&F[k]<F[k-1]+p[GAP]) F[k]=F[k-1]+p[GAP]; if(on&&(k==done||F[k-1]<=s)) F[k]+=p[PD]; } }
      else if(PM==4||PM==5){ double sh=p[PD]; double prev=(PM==4)?s:-1e18; for(int k=done;k<(int)F.size()&&sh>0;k++) if(F[k]>s&&D[k]<=s){ double sl=F[k]-prev-p[GAP]; if(prev>-1e17&&sl>0) sh=max(0.0,sh-sl); prev=F[k]; F[k]+=sh; } }
      else if(PM==6){ double prev=s; for(int k=done;k<(int)F.size();k++) if(F[k]>s&&D[k]<=s){ if(F[k]-prev>p[GAP]+p[WIN]) break; prev=F[k]; F[k]+=p[PD]; } }
    } else if(i.c=='C') g.push_back(F.size());
    else if(i.c=='E') return t;
    t+=max(i.st,1);
  }
  return -1;
}
double loss(const double*p){double s=0;for(auto&r:R){double e=sim(r.v,p)/r.T-1;s+=fabs(e)+20*e*e;}return s/R.size();}
int main(int c,char**a){
  H=atoi(a[1]);PM=atoi(a[2]); string fr=a[3]; int IT=atoi(a[4]); int show=atoi(a[5]);
  ifstream f("train.txt"); Row r; int m; while(f>>r.n>>r.b>>r.o>>r.T>>m){r.v.clear(); for(int i=0;i<m;i++){I x; f>>x.c>>x.st>>x.wb>>x.rb>>x.mask>>x.k; r.v.push_back(x);} R.push_back(r);}
  int nt=4; vector<vector<double>> best(nt); vector<double> bl(nt,1e9); vector<thread> th;
  for(int z=0;z<nt;z++) th.emplace_back([&,z]{mt19937 g(z+1); auto U=[&](double l,double h){return uniform_real_distribution<>(l,h)(g);};
    vector<double> p={U(3,12),U(10,40),U(200,270),U(14,18),U(0,4),U(20,150),U(0,4),U(0,16),U(0,15)}; for(int d=0;d<NP;d++){ if(fr[d]=='0') p[d]=0; if(fr[d]=='4') p[d]=4; if(fr[d]=='6') p[d]=16; if(fr[d]=='7') p[d]=17.08; if(fr[d]=='t') p[d]=6.1775; }
    vector<double> st={3,8,30,1.5,2,40,2,5,6}; double L=loss(p.data());
    for(int it=0;it<IT;it++){auto q=p;int n=1+g()%3;double sc=pow(10,U(-3,0));for(int j=0;j<n;j++){int d=g()%NP;if(fr[d]!='1')continue;q[d]=max(0.0,q[d]+st[d]*sc*normal_distribution<>()(g));}
      double M=loss(q.data()); if(M<L){L=M;p=q;}} bl[z]=L;best[z]=p;});
  for(auto&t:th)t.join(); int b=min_element(bl.begin(),bl.end())-bl.begin(); auto p=best[b]; auto s=bl; sort(s.begin(),s.end());
  printf("H%d PM%d %s loss %.5f (%.5f %.5f) ",H,PM,fr.c_str(),bl[b],s[1],s[3]); for(int i=0;i<NP;i++) if(fr[i]!='0') printf("%s=%.3f ",nm[i],p[i]);
  vector<double> e; for(auto&r:R) e.push_back(100*fabs(sim(r.v,p.data())/r.T-1)); sort(e.begin(),e.end()); printf(" med %.3f max %.3f\n",e[e.size()/2],e.back());
  if(show) for(auto&r:R) if(r.o!="batch1") printf("  %3s %3s %-8s %6.0f %8.1f %+.2f%%\n",r.n.c_str(),r.b.c_str(),r.o.c_str(),r.T,sim(r.v,p.data()),100*(sim(r.v,p.data())/r.T-1));
}
