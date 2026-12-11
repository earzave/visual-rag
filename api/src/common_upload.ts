/** Subconjunto de lo que multer entrega por archivo subido. */
export interface UploadedFileLike {
  buffer: Buffer;
  originalname: string;
  mimetype: string;
}
