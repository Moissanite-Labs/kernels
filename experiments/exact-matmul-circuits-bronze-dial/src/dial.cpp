#include "dial.hpp"
#include <charconv>
#include <iostream>
#include <fstream>
#include <string>
using namespace std;
using namespace dial44;
static void trace(ostream& f,const Config& c){
    auto p=compile(c);
    f<<"tile,slot,phase,issue,ready,begin,end,copy_blocked,bubble,read_replays\n";
    for(auto& e:p.tiles)f<<e.id<<","<<e.slot<<","<<e.ph<<","<<e.issue<<","<<e.ready<<","<<e.start
        <<","<<e.end<<","<<e.blocked<<","<<e.bubble<<","<<e.read.replays<<"\n";
    check(bool(f));
}
int main(int argc,char** argv)try{
    Config c;
    if(argc==13){
        auto arg=[&](int p){
            string s=argv[p];int x=0;
            auto res=from_chars(s.data(),s.data()+s.size(),x);
            check(res.ec==errc()&&res.ptr==s.data()+s.size());return x;
        };
        c.rows=arg(1);c.cols=arg(2);c.pack=arg(3);c.tiles=arg(4);
        c.latency=arg(5);c.write=arg(6);c.lut=arg(7);c.mma=arg(8);
        c.stride=arg(9);c.metallic=arg(10);c.age=arg(11);
        check(arg(12)==0||arg(12)==1);c.sharedPort=arg(12);
        trace(cout,c);return 0;
    }
    if(argc!=2)throw invalid_argument("dial OUTDIR | dial rows cols pack tiles latency write lut mma stride m age shared");
    string dir=argv[1];
    int broadcast[32]={};
    check(rounds(broadcast,32)==1);
    bool collision=false;
    try{rounds(broadcast,32,true);}catch(const invalid_argument&){collision=true;}
    check(collision);
    ofstream matrix(dir+"/banks.csv");
    matrix<<"target,rows,cols,pack,layout,profile,tiles,grid,read_waves,peak,read_replays,write_replays,copy_blocked,bubbles,finish,bytes_two_slots\n";
    int count=0;
    for(auto target:{"sm80","sm90","m1_max_model"})
    for(auto [rows,cols]:{pair{16,16},pair{32,32},pair{64,32},pair{64,64},pair{128,64}})
    for(int pack:{1,8})
    for(auto layout:{Layout::linear,Layout::xors,Layout::raw,Layout::coprime,Layout::even})
    for(int profile=0;profile<3;profile++){
        c={};c.rows=rows;c.cols=cols;c.pack=pack;c.layout=layout;
        c.sharedPort=profile==1;
        c.latency=profile==2?2048:6;
        auto p=compile(c);
        if(layout==Layout::coprime||layout==Layout::xors){
            check(!p.readReplays&&!p.writeReplays);
            if(profile<2)check(!p.bubbles);
            else check(p.bubbles>0);
        }
        vector<uint32_t> raw(c.words());iota(raw.begin(),raw.end(),0);
        for(auto& e:p.tiles){
            auto packed=packTile(c,raw.data(),e.id);
            for(int x=0;x<c.words();x++)check(packed[address(c,x,e.ph)]==raw[x]);
        }
        matrix<<target<<","<<rows<<","<<cols<<","<<pack<<","<<name(layout)<<","
            <<(profile==0?"split":profile==1?"shared":"slow")<<","<<c.tiles<<","
            <<grid(c.metallic,c.age)<<","<<p.tiles[0].read.waves<<","<<p.peak<<","
            <<p.readReplays<<","<<p.writeReplays<<","<<p.blocked<<","<<p.bubbles<<","
            <<p.finish<<","<<8*c.words()<<"\n";
        count++;
    }
    c={};c.rows=16;c.cols=16;c.tiles=4;c.latency=1;c.lut=0;c.mma=1;
    // Two half-warps, two cycles each. One startup cycle plus one
    // cycle per stored panel and two more cycles to match a beat.
    c.latency=3;
    ofstream song(dir+"/sonogram.csv");trace(song,c);
    c={};c.sharedPort=true;c.latency=24;
    ofstream tight(dir+"/tight.csv");trace(tight,c);
    check(matrix.good());
    cout<<"profiles="<<count<<" broadcast=1 duplicate_store=rejected\n";
}catch(const exception& e){cerr<<e.what()<<"\n";return 2;}
