declare module 'marchingsquares' {
  export interface IsoPolygon {
    points: [number, number][];
    holes?: [number, number][][];
  }
  export function isoContours(grid: number[][], threshold: number): IsoPolygon[];
}
