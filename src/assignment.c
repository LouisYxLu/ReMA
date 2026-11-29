/* Exact tie-order port of the existing shortest-augmenting-path implementation.
   Offline source-grid acceleration only. Deployment stays in Python. */
#include <stdlib.h>
#include <math.h>
int solve(const double *cost, int n, int m, int *cols) {
 double *u=calloc(n+1,sizeof(double)),*v=calloc(m+1,sizeof(double)),*minimum=malloc((m+1)*sizeof(double));
 int *p=calloc(m+1,sizeof(int)),*way=calloc(m+1,sizeof(int));
 unsigned char *used=calloc(m+1,1);
 if(!u||!v||!minimum||!p||!way||!used)return 1;
 for(int row=1;row<=n;row++) {
  p[0]=row;int col=0;
  for(int j=0;j<=m;j++){minimum[j]=INFINITY;used[j]=0;}
  do {
   used[col]=1;int active=p[col],next=-1;double best=INFINITY;
   for(int j=1;j<=m;j++)if(!used[j]){
    double reduced=cost[(active-1)*m+j-1]-u[active]-v[j];
    if(reduced<minimum[j]){minimum[j]=reduced;way[j]=col;}
    if(next<0||minimum[j]<best){best=minimum[j];next=j;}
   }
   double delta=minimum[next];
   for(int j=0;j<=m;j++){if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else minimum[j]-=delta;}
   col=next;
  }while(p[col]!=0);
  do {int previous=way[col];p[col]=p[previous];col=previous;}while(col!=0);
 }
 for(int j=1;j<=m;j++)if(p[j]>0)cols[p[j]-1]=j-1;
 free(u);free(v);free(minimum);free(p);free(way);free(used);return 0;
}
