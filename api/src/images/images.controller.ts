import {
  BadRequestException,
  Controller,
  Get,
  Header,
  Param,
  ParseIntPipe,
  Post,
  Query,
  Res,
  StreamableFile,
  UploadedFile,
  UseInterceptors,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import type { Response } from 'express';
import { UploadedFileLike } from '../common_upload';
import { ResearchClient } from '../research/research.client';

export const MAX_UPLOAD = 20 * 1024 * 1024;

@Controller('images')
export class ImagesController {
  constructor(private readonly research: ResearchClient) {}

  @Post()
  @UseInterceptors(FileInterceptor('file', { limits: { fileSize: MAX_UPLOAD } }))
  ingest(@UploadedFile() file?: UploadedFileLike) {
    if (!file) throw new BadRequestException("falta el campo 'file'");
    if (!file.mimetype.startsWith('image/')) throw new BadRequestException('el archivo debe ser una imagen');
    return this.research.ingest(file);
  }

  @Get(':id')
  get(@Param('id', ParseIntPipe) id: number) {
    return this.research.getImage(id);
  }

  @Get(':id/reconstruct')
  @Header('Content-Type', 'image/png')
  async reconstruct(
    @Param('id', ParseIntPipe) id: number,
    @Query('method') method = 'codes',
    @Res({ passthrough: true }) res: Response,
  ) {
    const { png, codeBytes } = await this.research.reconstruct(id, method);
    if (codeBytes) res.setHeader('X-Code-Bytes', codeBytes);
    return new StreamableFile(png);
  }
}
