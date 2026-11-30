import type { ContourPlane, XY } from './contourEdit';

export type SnapTarget = { index: number; point: XY; kind: 'mask' | 'image' };
type Segment = { id: number; a: XY; b: XY; label: number };
type Candidate = { point: XY; kind: 'mask' | 'image'; offset: number; segment?: Segment };

/** Local edge capture in native pixel coordinates; no image or label resampling. */
export class ContourSnapper {
  private gx: Float32Array;
  private gy: Float32Array;
  private threshold: number;
  private bins = new Map<string, Segment[]>();
  private held = new Map<number, Candidate>();
  private capture = 3;
  private release = 4.5;

  constructor(private plane: ContourPlane) {
    const { width: w, height: h, image, other } = plane;
    const horizontal = new Float32Array(image.length), blurred = new Float32Array(image.length);
    const kernel = [1, 4, 6, 4, 1];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      for (let d = -2; d <= 2; d++) horizontal[y*w+x] += (image[y*w+Math.max(0,Math.min(w-1,x+d))] || 0) * kernel[d+2] / 16;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      for (let d = -2; d <= 2; d++) blurred[y*w+x] += horizontal[Math.max(0,Math.min(h-1,y+d))*w+x] * kernel[d+2] / 16;
    }
    this.gx = new Float32Array(image.length); this.gy = new Float32Array(image.length);
    const magnitudes: number[] = [], intensities: number[] = [], differences: number[] = [];
    for (let y = 1; y < h-1; y++) for (let x = 1; x < w-1; x++) {
      const i = y*w+x;
      this.gx[i] = (blurred[i+1]-blurred[i-1])/2; this.gy[i] = (blurred[i+w]-blurred[i-w])/2;
      if (i % 7 === 0) {
        magnitudes.push(Math.hypot(this.gx[i], this.gy[i]));
        if (Number.isFinite(image[i])) intensities.push(image[i]);
        differences.push(Math.abs(image[i+1]-image[i]));
      }
    }
    for (const samples of [magnitudes,intensities,differences]) samples.sort((a,b)=>a-b);
    const quantile = (v: number[], p: number) => v[Math.min(v.length-1,Math.floor(v.length*p))] ?? 0;
    this.threshold = Math.max(1e-6, quantile(magnitudes,.9)*.45,
      (quantile(intensities,.99)-quantile(intensities,.01))*.012, quantile(differences,.5)*.7);
    let id = 0;
    const add = (a: XY, b: XY, label: number) => {
      const segment = { id: id++, a, b, label };
      const key = `${Math.floor((a[0]+b[0])/16)}:${Math.floor((a[1]+b[1])/16)}`;
      const list = this.bins.get(key) ?? []; list.push(segment); this.bins.set(key,list);
    };
    for (let y=0;y<h;y++) for(let x=0;x<w;x++) {
      const current = other[y*w+x];
      if (x && current !== other[y*w+x-1]) add([x-.5,y-.5],[x-.5,y+.5],current || other[y*w+x-1]);
      if (y && current !== other[(y-1)*w+x]) add([x-.5,y-.5],[x+.5,y-.5],current || other[(y-1)*w+x]);
    }
  }

  private sample(values: Float32Array, x: number, y: number): number {
    const {width:w,height:h} = this.plane;
    if(x<1||y<1||x>=w-2||y>=h-2) return 0;
    const ix=Math.floor(x),iy=Math.floor(y),fx=x-ix,fy=y-iy,i=iy*w+ix;
    return (1-fy)*((1-fx)*values[i]+fx*values[i+1])+fy*((1-fx)*values[i+w]+fx*values[i+w+1]);
  }

  private intersect(p: XY, n: XY, segment: Segment, range: number): Candidate | null {
    const vertical = segment.a[0] === segment.b[0], axis = vertical ? 0 : 1, tangent = 1-axis;
    if (Math.abs(n[axis]) < .55) return null;
    const offset = (segment.a[axis]-p[axis])/n[axis], along = p[tangent]+offset*n[tangent];
    if(Math.abs(offset)>range || along<Math.min(segment.a[tangent],segment.b[tangent])-.001 || along>Math.max(segment.a[tangent],segment.b[tangent])+.001) return null;
    return {point:[p[0]+n[0]*offset,p[1]+n[1]*offset],kind:'mask',offset,segment};
  }

  private candidate(p: XY, n: XY, index: number): Candidate | null {
    const held = this.held.get(index);
    if(held?.segment) {
      const same = this.intersect(p,n,held.segment,this.release);
      if(same) return same;
    }
    let nearest: Candidate | null = null;
    for(let by=Math.floor((p[1]-this.capture)/8);by<=Math.floor((p[1]+this.capture)/8);by++)
      for(let bx=Math.floor((p[0]-this.capture)/8);bx<=Math.floor((p[0]+this.capture)/8);bx++)
        for(const segment of this.bins.get(`${bx}:${by}`) ?? []) {
          const value = this.intersect(p,n,segment,this.capture);
          if(value && (!nearest || Math.abs(value.offset)<Math.abs(nearest.offset))) nearest=value;
        }
    if(nearest) return nearest;
    const tangent: XY = [-n[1],n[0]];
    const strength = (d: number) => {
      const values = [-1.5,0,1.5].map(s=> {
        const x=p[0]+n[0]*d+tangent[0]*s,y=p[1]+n[1]*d+tangent[1]*s;
        return this.sample(this.gx,x,y)*n[0]+this.sample(this.gy,x,y)*n[1];
      });
      // A consistent edge must extend along the contour, rather than being one bright voxel.
      if(values.some(v=>v*values[1]<=0)) return 0;
      return Math.min(...values.map(Math.abs));
    };
    let best = -Infinity;
    for(let d=-this.release;d<=this.release;d+=.25) {
      let point: XY = [p[0]+n[0]*d,p[1]+n[1]*d];
      const retained = held?.kind==='image' && Math.hypot(point[0]-held.point[0],point[1]-held.point[1])<.8;
      if(Math.abs(d)>this.capture && !retained) continue;
      const g=strength(d),before=strength(d-.5),after=strength(d+.5);
      if(g<this.threshold || g<before || g<after || g<=Math.min(before,after)+this.threshold*.01) continue;
      const denominator = before-2*g+after;
      const offset = d + (Math.abs(denominator)>1e-9 ? Math.max(-.25,Math.min(.25,.25*(before-after)/denominator)) : 0);
      point = [p[0]+n[0]*offset,p[1]+n[1]*offset];
      if(Math.abs(offset)>(retained ? this.release : this.capture)) continue;
      const score=Math.min(3,g/this.threshold)-Math.abs(d)*.3+(retained ? .4 : 0);
      if(score>best) {best=score;nearest={point,kind:'image',offset};}
    }
    return nearest;
  }

  reset() { this.held.clear(); }

  apply(points: XY[], weights: number[]): { points: XY[]; targets: SnapTarget[] } {
    const n=points.length, candidates = new Map<number,Candidate>();
    for(let i=0;i<n;i++) {
      if(weights[i]<.18) continue;
      const a=points[(i+n-3)%n],b=points[(i+3)%n],length=Math.hypot(b[0]-a[0],b[1]-a[1]);
      if(length<.1) continue;
      const candidate=this.candidate(points[i],[-(b[1]-a[1])/length,(b[0]-a[0])/length],i);
      if(candidate) candidates.set(i,candidate);
    }
    const result=points.map(p=>[...p] as XY),targets: SnapTarget[]=[];this.held.clear();
    for(const [i,value] of candidates) {
      const neighbors=[-2,-1,1,2].map(d=>candidates.get((i+n+d)%n));
      if(neighbors.filter(v=>v?.kind===value.kind && Math.abs(v.offset-value.offset)<1.5).length<2) continue;
      const influence=Math.min(1,Math.max(0,(weights[i]-.18)/.32));
      result[i]=[points[i][0]+(value.point[0]-points[i][0])*influence,points[i][1]+(value.point[1]-points[i][1])*influence];
      this.held.set(i,value);
      if(influence>.8) targets.push({index:i,point:value.point,kind:value.kind});
    }
    if (!targets.length) { this.held.clear(); return {points,targets}; }
    return {points:result,targets};
  }
}
