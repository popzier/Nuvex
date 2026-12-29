// Simulator-only, single-thread, synthetic file. No system-cache eviction.
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>

enum { BANK = 24, ROUTES = 8, LENGTH = BANK*(204800*2+270336), ROUNDS = 12 };
static const size_t bytes[]={204800,204800,270336};
static const char *names[]={"fresh","advise4","touch4","alias4","touch8","alias8","advise8","miss4"};
enum { MODES = sizeof(names)/sizeof(*names) };
static size_t page;
static uint32_t random_state = 23917;
static uint32_t rnd(void){ random_state ^= random_state<<13;random_state ^= random_state>>17;random_state ^= random_state<<5;return random_state; }
static void shuffle(int *a,int n){for(int i=n-1;i>0;--i){int j=rnd()%(i+1);int b=a[i];a[i]=a[j];a[j]=b;}}
static void check(int cond,const char *label){if(!cond){perror(label);exit(1);}}
static task_events_info_data_t snap(void) {
    task_events_info_data_t ev={0};
    mach_msg_type_number_t n=TASK_EVENTS_INFO_COUNT;
    check(task_info(mach_task_self(),TASK_EVENTS_INFO,(task_info_t)&ev,&n)==KERN_SUCCESS && n==TASK_EVENTS_INFO_COUNT,"task_info");
    return ev;
}
static unsigned char *mapfile(int fd){
    void *p=mmap(NULL,LENGTH,PROT_READ,MAP_PRIVATE,fd,0);
    check(p!=MAP_FAILED,"mmap");
    return p;
}
static int resident(const unsigned char *p){
    char vec[8192]={0};
    const size_t n=(LENGTH+page-1)/page;
    check(sizeof vec>=n,"mincore vec");
    check(!mincore(p,LENGTH,vec),"mincore");
    int count=0;for(size_t i=0;i<n;++i)count+=!!(vec[i]&MINCORE_INCORE);
    return count;
}
static size_t offset(int expert,int m){return (m==0?0:m==1?BANK*bytes[0]:BANK*(bytes[0]+bytes[1]))+expert*bytes[m];}
static uint64_t scan(const unsigned char *p,const int *route){
    const volatile unsigned char *base=p;
    uint64_t sum=0;
    for(int m=0;m<3;++m)for(int i=0;i<ROUTES;++i){
        const size_t off=offset(route[i],m);
        for(size_t j=0;j<bytes[m];j+=128)sum+=base[off+j];
    }
    return sum;
}
static int prepare(int mode,unsigned char *base,const int *route){
    int n=mode==0?0:mode>=4&&mode<=6?8:4;
    int pages=0;
    for(int i=0;i<n;++i){
        const int ex=route[mode==7 ? 8+i : n==4&&i==3 ? 8 : i];
        for(int m=0;m<3;++m){
            const size_t off=offset(ex,m),lo=(off+page-1)/page*page,hi=(off+bytes[m])/page*page;
            if(mode==1||mode==6)check(!madvise(base+lo,hi-lo,MADV_WILLNEED),"madvise");
            else for(size_t j=lo;j<hi;j+=page)(void)*(volatile const unsigned char *)(base+j);
            pages+=(int)((hi-lo)/page);
        }
    }
    return pages;
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    char path[4096];
    check(snprintf(path,sizeof path,"%s/sim-pages-XXXXXX",argv[1])<(int)sizeof path,"path");
    int fd=mkstemp(path); check(fd>=0,"mkstemp");check(unlink(path)==0,"unlink");
    page=(size_t)getpagesize();
    uint32_t buf[16384];
    for(size_t i=0;i<LENGTH;){
        for(size_t j=0;j<sizeof(buf)/4;++j)buf[j]=rnd();
        size_t chunk=LENGTH-i > sizeof(buf) ? sizeof(buf) : LENGTH-i;
        check(write(fd,buf,chunk)==(ssize_t)chunk,"write");i+=chunk;
    }
    mach_timebase_info_data_t info;mach_timebase_info(&info);
    double us=(double)info.numer/info.denom/1000.;
    fprintf(stderr,"bytes=%d page=%zu pages=%zu routes=%d rounds=%d\n",LENGTH,page,(LENGTH+page-1)/page,ROUTES,ROUNDS);
    puts("round,mode,resident,prepared,prep_faults,prep_in,scan_faults,scan_in,hot_faults,hot_in,cow,prep_us,scan_us,hot_us,checksum");
    int route[BANK],modes[MODES];
    for(int i=0;i<BANK;++i)route[i]=i;
    for(int m=0;m<MODES;++m)modes[m]=m;
    for(int round=-1;round<ROUNDS;++round){
        shuffle(route,BANK);shuffle(modes,MODES);
        uint64_t ref=0;
        for(int j=0;j<MODES;++j){
            int mode=modes[j];
            unsigned char *target=mapfile(fd), *alias=mapfile(fd);
            int in_core=resident(target);
            task_events_info_data_t a=snap();
            uint64_t t0=mach_absolute_time();
            int prepared=prepare(mode,mode==3||mode==5?alias:target,route);
            uint64_t t1=mach_absolute_time();
            task_events_info_data_t b=snap();
            uint64_t t2=mach_absolute_time();
            uint64_t first=scan(target,route);
            uint64_t t3=mach_absolute_time();
            task_events_info_data_t c=snap();
            uint64_t t4=mach_absolute_time();
            uint64_t hot=scan(target,route);
            uint64_t t5=mach_absolute_time();
            task_events_info_data_t e=snap();
            if(j==0)ref=first;
            check(first==hot&&first==ref,"checksum");
            if(round>=0)printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%llu\n",round,names[mode],in_core,prepared,b.faults-a.faults,b.pageins-a.pageins,c.faults-b.faults,c.pageins-b.pageins,e.faults-c.faults,e.pageins-c.pageins,e.cow_faults-a.cow_faults,(t1-t0)*us,(t3-t2)*us,(t5-t4)*us,(unsigned long long)hot);
            check(!munmap(alias,LENGTH)&&!munmap(target,LENGTH),"munmap");
        }
    }
    close(fd);return 0;
}
