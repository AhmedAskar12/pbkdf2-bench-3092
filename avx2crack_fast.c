#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>
#include <omp.h>
#include <openssl/sha.h>

#define MAXU 16
#define ITER 600000

static const uint32_t K256[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

#define ROR(x,n) _mm256_or_si256(_mm256_srli_epi32((x),(n)), _mm256_slli_epi32((x),32-(n)))

#define CH32(x,y,z) _mm256_xor_si256((z), _mm256_and_si256((x), _mm256_xor_si256((y),(z))))
#define MAJ32(x,y,z) _mm256_or_si256(_mm256_and_si256((x),(y)), _mm256_and_si256((z), _mm256_or_si256((x),(y))))
#define BSIG0_32(x) _mm256_xor_si256(_mm256_xor_si256(ROR((x),2),ROR((x),13)),ROR((x),22))
#define BSIG1_32(x) _mm256_xor_si256(_mm256_xor_si256(ROR((x),6),ROR((x),11)),ROR((x),25))
#define SIG0_32(x) _mm256_xor_si256(_mm256_xor_si256(ROR((x),7),ROR((x),18)),_mm256_srli_epi32((x),3))
#define SIG1_32(x) _mm256_xor_si256(_mm256_xor_si256(ROR((x),17),ROR((x),19)),_mm256_srli_epi32((x),10))

static inline void sha256_8(__m256i st[8], const __m256i in[16]){
  __m256i w[16];
  for(int j=0;j<16;j++) w[j]=in[j];
  __m256i a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
  int i;
  #pragma GCC unroll 16
  for(i=0;i<16;i++){
    __m256i wi=w[i];
    __m256i S1=BSIG1_32(e);
    __m256i ch=CH32(e,f,g);
    __m256i t1=_mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(h,S1),ch), _mm256_add_epi32(_mm256_set1_epi32((int)K256[i]),wi));
    __m256i S0=BSIG0_32(a);
    __m256i maj=MAJ32(a,b,c);
    __m256i t2=_mm256_add_epi32(S0,maj);
    h=g; g=f; f=e; e=_mm256_add_epi32(d,t1); d=c; c=b; b=a; a=_mm256_add_epi32(t1,t2);
  }
  #pragma GCC unroll 48
  for(i=16;i<64;i++){
    __m256i wm16=w[i&15], wm15=w[(i+1)&15], wm7=w[(i+9)&15], wm2=w[(i+14)&15];
    __m256i wi=_mm256_add_epi32(_mm256_add_epi32(wm16,wm7), _mm256_add_epi32(SIG0_32(wm15),SIG1_32(wm2)));
    w[i&15]=wi;
    __m256i S1=BSIG1_32(e);
    __m256i ch=CH32(e,f,g);
    __m256i t1=_mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(h,S1),ch), _mm256_add_epi32(_mm256_set1_epi32((int)K256[i]),wi));
    __m256i S0=BSIG0_32(a);
    __m256i maj=MAJ32(a,b,c);
    __m256i t2=_mm256_add_epi32(S0,maj);
    h=g; g=f; f=e; e=_mm256_add_epi32(d,t1); d=c; c=b; b=a; a=_mm256_add_epi32(t1,t2);
  }
  st[0]=_mm256_add_epi32(st[0],a); st[1]=_mm256_add_epi32(st[1],b);
  st[2]=_mm256_add_epi32(st[2],c); st[3]=_mm256_add_epi32(st[3],d);
  st[4]=_mm256_add_epi32(st[4],e); st[5]=_mm256_add_epi32(st[5],f);
  st[6]=_mm256_add_epi32(st[6],g); st[7]=_mm256_add_epi32(st[7],h);
}

static inline void set_iv(__m256i h[8]){
  h[0]=_mm256_set1_epi32(0x6a09e667); h[1]=_mm256_set1_epi32((int)0xbb67ae85);
  h[2]=_mm256_set1_epi32(0x3c6ef372); h[3]=_mm256_set1_epi32((int)0xa54ff53a);
  h[4]=_mm256_set1_epi32(0x510e527f); h[5]=_mm256_set1_epi32((int)0x9b05688c);
  h[6]=_mm256_set1_epi32(0x1f83d9ab); h[7]=_mm256_set1_epi32(0x5be0cd19);
}

// build inner/outer base states from 8 keys (each 64 bytes padded)
static void build_bases(const uint8_t keys[8][64], __m256i inner[8], __m256i outer[8]){
  __m256i wi[16], wo[16];
  for(int j=0;j<16;j++){
    int32_t ip[8], op[8];
    for(int l=0;l<8;l++){
      const uint8_t *k=keys[l]+4*j;
      uint32_t v=((uint32_t)k[0]<<24)|((uint32_t)k[1]<<16)|((uint32_t)k[2]<<8)|k[3];
      ip[l]=(int32_t)(v^0x36363636u); op[l]=(int32_t)(v^0x5c5c5c5cu);
    }
    wi[j]=_mm256_setr_epi32(ip[0],ip[1],ip[2],ip[3],ip[4],ip[5],ip[6],ip[7]);
    wo[j]=_mm256_setr_epi32(op[0],op[1],op[2],op[3],op[4],op[5],op[6],op[7]);
  }
  set_iv(inner); sha256_8(inner, wi);
  set_iv(outer); sha256_8(outer, wo);
}

// block from 32-byte message (per-lane state words) with total length 96 bytes (64+32)
static inline void digest_block(__m256i w[16], const __m256i d[8]){
  for(int j=0;j<8;j++) w[j]=d[j];
  w[8]=_mm256_set1_epi32((int)0x80000000);
  for(int j=9;j<15;j++) w[j]=_mm256_setzero_si256();
  w[15]=_mm256_set1_epi32(768);
}

// same-for-all-lanes message block(s): msg length ml (<=119); total HMAC length 64+ml
static void msg_blocks_same(__m256i w[2][16], const uint8_t *msg, int ml, int *nb){
  uint8_t blk[128]; memset(blk,0,128);
  memcpy(blk,msg,ml); blk[ml]=0x80;
  uint64_t bits=(uint64_t)(64+ml)*8;
  int total = (ml<=55)?1:2;
  int nbytes = total*64;
  for(int i=0;i<8;i++) blk[nbytes-1-i]=(bits>>(8*i))&0xff;
  for(int b=0;b<total;b++){
    int32_t tmp[16];
    for(int j=0;j<16;j++){ const uint8_t*k=blk+64*b+4*j; tmp[j]=(int32_t)(((uint32_t)k[0]<<24)|((uint32_t)k[1]<<16)|((uint32_t)k[2]<<8)|k[3]); }
    for(int j=0;j<16;j++) w[b][j]=_mm256_set1_epi32(tmp[j]);
  }
  *nb=total;
}

static inline void copy_st(__m256i dst[8], const __m256i src[8]){ for(int i=0;i<8;i++) dst[i]=src[i]; }
static inline void xor_st(__m256i t[8], const __m256i u[8]){ for(int i=0;i<8;i++) t[i]=_mm256_xor_si256(t[i],u[i]); }

// hmac with arbitrary message (ml <= 119), all-lanes-same message
static void hmac_same(const __m256i inner[8], const __m256i outer[8], const uint8_t*msg, int ml, __m256i out[8]){
  __m256i w[2][16]; int nb; msg_blocks_same(w,msg,ml,&nb);
  __m256i st[8]; copy_st(st,inner);
  for(int b=0;b<nb;b++) sha256_8(st,w[b]);
  __m256i wd[16]; digest_block(wd, st);
  copy_st(out, outer); sha256_8(out, wd);
}

// PBKDF2-HMAC-SHA256 one block, 8 lanes (keys differ), same salt
static void pbkdf2_8(const uint8_t keys[8][64], const uint8_t *salt, int slen, int iters, __m256i T[8]){
  __m256i inner[8], outer[8]; build_bases(keys, inner, outer);
  uint8_t msg[256]; memcpy(msg,salt,slen); msg[slen]=0; msg[slen+1]=0; msg[slen+2]=0; msg[slen+3]=1;
  __m256i U[8];
  hmac_same(inner, outer, msg, slen+4, U);
  copy_st(T, U);
  __m256i st[8], w[16];
  for(int i=1;i<iters;i++){
    digest_block(w, U);
    copy_st(st, inner); sha256_8(st, w);
    digest_block(w, st);
    copy_st(U, outer); sha256_8(U, w);
    xor_st(T, U);
  }
}

static void extract_st(const __m256i st[8], uint8_t out[8][32]){
  uint32_t tmp[8];
  for(int j=0;j<8;j++){
    _mm256_storeu_si256((__m256i*)tmp, st[j]);
    for(int l=0;l<8;l++){ uint32_t v=tmp[l]; out[l][4*j]=v>>24; out[l][4*j+1]=v>>16; out[l][4*j+2]=v>>8; out[l][4*j+3]=v; }
  }
}

static const char B64A[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static void b64e32(const uint8_t *in, char*out){
  int o=0;
  for(int i=0;i<30;i+=3){
    unsigned a=in[i], b=in[i+1], c=in[i+2];
    out[o++]=B64A[a>>2]; out[o++]=B64A[((a&3)<<4)|(b>>4)]; out[o++]=B64A[((b&15)<<2)|(c>>6)]; out[o++]=B64A[c&63];
  }
  { unsigned a=in[30], b=in[31];
    out[o++]=B64A[a>>2]; out[o++]=B64A[((a&3)<<4)|(b>>4)]; out[o++]=B64A[(b&15)<<2]; out[o++]='='; }
  out[o]=0; // 44 chars
}

static int b64d(const char*s, unsigned char*out){ static signed char T[256]; static int init=0;
  if(!init){ init=1; memset(T,-1,sizeof T); const char*A=B64A; for(int i=0;i<64;i++) T[(unsigned char)A[i]]=i; }
  int v=0,b=0,n=0; for(const char*p=s;*p && *p!='=';p++){ int c=T[(unsigned char)*p]; if(c<0) continue; v=(v<<6)|c; b+=6; if(b>=8){ b-=8; out[n++]=(v>>b)&0xff; } }
  return n; }

static char emails[MAXU][128]; static int elen[MAXU];
static uint8_t salts[MAXU][64]; static int slen[MAXU];
static uint8_t hashes[MAXU][32];
static int excl[MAXU];
static int nusers=0;

int main(int argc, char**argv){
  if(argc>1 && !strcmp(argv[1],"--selftest")){
    uint8_t msg[3]={'a','b','c'}; uint8_t blk[64]; memset(blk,0,64); memcpy(blk,msg,3); blk[3]=0x80;
    uint64_t bits=24; for(int i=0;i<8;i++) blk[63-i]=(bits>>(8*i))&0xff;
    __m256i w[16]; for(int j=0;j<16;j++){ uint32_t v=((uint32_t)blk[4*j]<<24)|(blk[4*j+1]<<16)|(blk[4*j+2]<<8)|blk[4*j+3]; w[j]=_mm256_set1_epi32((int)v); }
    __m256i st[8]; set_iv(st); sha256_8(st, w);
    uint8_t out[8][32]; extract_st(st, out);
    for(int i=0;i<32;i++) printf("%02x", out[0][i]); printf("\n");
    return 0;
  }
  if(argc<4){ fprintf(stderr,"usage: %s users.tsv candfile [primary|all] [skipN] [limitN]\n",argv[0]); return 1; }
  FILE*f=fopen(argv[1],"r"); if(!f){perror("users");return 1;}
  char line[1024];
  while(fgets(line,sizeof line,f)){
    char *nl=strchr(line,'\n'); if(nl)*nl=0; if(!line[0]) continue;
    char *lp=line; char *e=strsep(&lp,"\t"), *h=strsep(&lp,"\t"), *s=strsep(&lp,"\t");
    if(!e||!h||!s) continue;
    for(char*p=e;*p;p++) *p=(*p>='A'&&*p<='Z')?*p+32:*p;
    strncpy(emails[nusers],e,127); elen[nusers]=strlen(e);
    b64d(h,hashes[nusers]); slen[nusers]=b64d(s,salts[nusers]);
    excl[nusers]=!strcmp(e,"ana.rosa@utech.cx")||!strcmp(e,"anderson.finger@utech.cx")||!strcmp(e,"gabriel.nascimento@utech.cx");
    nusers++;
  }
  fclose(f);
  int mode = (argc>3 && !strcmp(argv[3],"all")) ? 1 : 0;
  FILE*g=fopen(argv[2],"r"); if(!g){perror("cand");return 1;}
  size_t cap=1<<20, n=0; char **cands=malloc(cap*sizeof(char*));
  char buf[2048];
  while(fgets(buf,sizeof buf,g)){ size_t l=strlen(buf); while(l&&(buf[l-1]=='\n'||buf[l-1]=='\r')) buf[--l]=0; if(!l) continue;
    if(n==cap){ cap*=2; cands=realloc(cands,cap*sizeof(char*)); } cands[n++]=strdup(buf); }
  fclose(g);
  long skip=(argc>4)?atol(argv[4]):0; if(skip<0) skip=0;
  long limit=(argc>5)?atol(argv[5]):(long)n; if(skip+limit>(long)n) limit=(long)n-skip;
  long ngroups=(limit+7)/8;
  fprintf(stderr,"users=%d mode=%s cands=%zu skip=%ld limit=%ld groups=%ld threads=%d\n",nusers,mode?"all":"primary",n,skip,limit,ngroups,omp_get_max_threads());
  double t0=omp_get_wtime();
  int found=0;
  #pragma omp parallel for schedule(dynamic,1)
  for(long gi=0; gi<ngroups; gi++){
    const char *pwd[8]; int plen[8];
    for(int l=0;l<8;l++){ long idx=skip+gi*8+l; if(idx<(long)n && gi*8+l<limit){ pwd[l]=cands[idx]; plen[l]=strlen(pwd[l]); } else { pwd[l]=""; plen[l]=0; } }
    for(int u=0; u<nusers; u++){
      if(!mode && excl[u]) continue;
      uint8_t keys[8][64];
      for(int l=0;l<8;l++){
        memset(keys[l],0,64);
        if(plen[l]<=64) memcpy(keys[l],pwd[l],plen[l]);
        else SHA256((const unsigned char*)pwd[l], plen[l], keys[l]);
      }
      __m256i mkst[8]; pbkdf2_8(keys, (const uint8_t*)emails[u], elen[u], ITER, mkst);
      uint8_t mk[8][32]; extract_st(mkst, mk);
      // mph: HMAC(key=mk, msg=pwd||0x00000001)
      uint8_t mphb[8][32]; char mphs[8][64];
      uint8_t km[8][64]; for(int l=0;l<8;l++){ memset(km[l],0,64); memcpy(km[l],mk[l],32); }
      __m256i ib[8], ob[8]; build_bases(km, ib, ob);
      for(int l=0;l<8;l++){
        uint8_t msg[2048]; memcpy(msg,pwd[l],plen[l]); msg[plen[l]]=0; msg[plen[l]+1]=0; msg[plen[l]+2]=0; msg[plen[l]+3]=1;
        // message differs per lane! Need per-lane HMAC: do scalar-lane using vectors would be wrong.
        // compute via single-lane: we cheat by building 8 keys where only lane l differs? Instead do scalar SHA256 HMAC.
        (void)msg;
      }
      // per-lane HMAC for mph using scalar SHA256 (cheap: 1-2 blocks)
      for(int l=0;l<8;l++){
        uint8_t msg[2048+8]; memcpy(msg,pwd[l],plen[l]); msg[plen[l]]=0; msg[plen[l]+1]=0; msg[plen[l]+2]=0; msg[plen[l]+3]=1;
        int ml=plen[l]+4;
        uint8_t keypad[64]; memset(keypad,0,64); memcpy(keypad,mk[l],32);
        uint8_t ip[64], op[64]; for(int i=0;i<64;i++){ ip[i]=keypad[i]^0x36; op[i]=keypad[i]^0x5c; }
        SHA256_CTX c; SHA256_Init(&c); SHA256_Update(&c,ip,64); SHA256_Update(&c,msg,ml); SHA256_Final(mphb[l],&c);
        SHA256_Init(&c); SHA256_Update(&c,op,64); SHA256_Update(&c,mphb[l],32); SHA256_Final(mphb[l],&c);
        b64e32(mphb[l], mphs[l]);
      }
      // step 3: pbkdf2 with keys=mphs (44 bytes), salt=user salt
      uint8_t keys3[8][64];
      for(int l=0;l<8;l++){ memset(keys3[l],0,64); memcpy(keys3[l],mphs[l],44); }
      __m256i shst[8]; pbkdf2_8(keys3, salts[u], slen[u], ITER, shst);
      uint8_t sh[8][32]; extract_st(shst, sh);
      for(int l=0;l<8;l++){
        if(plen[l]==0 && pwd[l][0]==0) continue;
        if(!memcmp(sh[l],hashes[u],32)){
          #pragma omp critical
          { printf("FOUND user=%s pwd=%s idx=%ld\n", emails[u], pwd[l], (gi*8+l)); fflush(stdout); found++; }
        }
      }
    }
    if((gi & 31)==0){
      double dt=omp_get_wtime()-t0;
      #pragma omp critical
      fprintf(stderr,"progress %ld/%ld t=%.1fs cand/s=%.1f\n", gi, ngroups, dt, (double)(gi*8+1)/(dt>0?dt:1));
    }
  }
  double dt=omp_get_wtime()-t0;
  fprintf(stderr,"DONE %.1fs cand/s=%.1f found=%d\n", dt, (double)limit/(dt>0?dt:1), found);
  return 0;
}
