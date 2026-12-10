// Exact point-to-triangle distance within a bounded replacement band.
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>

using Vec = std::array<double,3>;

static Vec operator-(Vec a, Vec b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
static Vec operator*(Vec a, double w) { return {a[0]*w,a[1]*w,a[2]*w}; }
static double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static double sq(Vec a) { return dot(a,a); }

struct Face {
    Vec a,b,c,lo,hi,center;
};

static double distance_sq(const Face& f, Vec p) {
    const Vec ab=f.b-f.a, ac=f.c-f.a, ap=p-f.a;
    const double d1=dot(ab,ap), d2=dot(ac,ap);
    if (d1<=0 && d2<=0) return sq(ap);
    const Vec bp=p-f.b;
    const double d3=dot(ab,bp), d4=dot(ac,bp);
    if (d3>=0 && d4<=d3) return sq(bp);
    const double vc=d1*d4-d3*d2;
    if (vc<=0 && d1>=0 && d3<=0) return sq(ap-ab*(d1/(d1-d3)));
    const Vec cp=p-f.c;
    const double d5=dot(ab,cp), d6=dot(ac,cp);
    if (d6>=0 && d5<=d6) return sq(cp);
    const double vb=d5*d2-d1*d6;
    if (vb<=0 && d2>=0 && d6<=0) return sq(ap-ac*(d2/(d2-d6)));
    const double va=d3*d6-d5*d4;
    if (va<=0 && d4>=d3 && d5>=d6)
        return sq(bp-(f.c-f.b)*((d4-d3)/(d4-d3+d5-d6)));
    const double denom=1.0/(va+vb+vc);
    return sq(ap-ab*(vb*denom)-ac*(vc*denom));
}

struct Node {
    Vec lo,hi;
    int begin,end,left=-1,right=-1;

    double bound(Vec p) const {
        double result=0;
        for (int k=0;k<3;++k) {
            const double d=std::max({lo[k]-p[k],p[k]-hi[k],0.0});
            result+=d*d;
        }
        return result;
    }
};

class Bvh {
    std::vector<Face> faces;
    std::vector<Node> nodes;

    int build(int begin, int end) {
        Node node{faces[begin].lo,faces[begin].hi,begin,end};
        for (int i=begin+1;i<end;++i)
            for (int k=0;k<3;++k) {
                node.lo[k]=std::min(node.lo[k],faces[i].lo[k]);
                node.hi[k]=std::max(node.hi[k],faces[i].hi[k]);
            }
        const int index=static_cast<int>(nodes.size());
        nodes.push_back(node);
        if (end-begin<=8) return index;
        const Vec extent=node.hi-node.lo;
        const int axis=static_cast<int>(std::max_element(extent.begin(),extent.end())-extent.begin());
        const int mid=(begin+end)/2;
        std::nth_element(faces.begin()+begin,faces.begin()+mid,faces.begin()+end,
                         [axis](const Face& a,const Face& b){return a.center[axis]<b.center[axis];});
        const int left=build(begin,mid), right=build(mid,end);
        nodes[index].left=left; nodes[index].right=right;
        return index;
    }

    void query(int id, Vec p, double& best) const {
        const Node& node=nodes[id];
        if (node.bound(p)>=best) return;
        if (node.left<0) {
            for (int i=node.begin;i<node.end;++i) best=std::min(best,distance_sq(faces[i],p));
            return;
        }
        int a=node.left,b=node.right;
        if (nodes[a].bound(p)>nodes[b].bound(p)) std::swap(a,b);
        query(a,p,best);
        query(b,p,best);
    }

public:
    Bvh(const double* triangles, int size) {
        faces.reserve(size);
        nodes.reserve(size/2);
        for (int i=0;i<size;++i) {
            const double* t=triangles+9*i;
            Face f{{t[0],t[1],t[2]},{t[3],t[4],t[5]},{t[6],t[7],t[8]},{},{},{}};
            for (int k=0;k<3;++k) {
                f.lo[k]=std::min({f.a[k],f.b[k],f.c[k]});
                f.hi[k]=std::max({f.a[k],f.b[k],f.c[k]});
                f.center[k]=(f.a[k]+f.b[k]+f.c[k])/3.0;
            }
            faces.push_back(f);
        }
        build(0,size);
    }

    double closest_sq(const double* x, double upper) const {
        query(0,{x[0],x[1],x[2]},upper);
        return upper;
    }
};

extern "C" void nearest_band_sq(const double* triangles,int triangle_count,
                                const double* points,int point_count,double band,double* output) {
    const Bvh mesh(triangles,triangle_count);
    #pragma omp parallel for schedule(dynamic,2048) num_threads(8)
    for (int i=0;i<point_count;++i) output[i]=mesh.closest_sq(points+3*i,band*band);
}
